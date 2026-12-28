//! "Does it know, or is it guessing?": asks the same question several times and marks the claims
//! that do not survive being asked again.
//!
//! A model writes one token at a time from a spread of likely ones, so a claim it holds firmly
//! comes back whichever way the dice fall, and a claim it is inventing does not. This never checks
//! anything against the world. It reports only whether the model agrees with itself.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, ensure};

use crate::chat::Prompt;
use crate::ollama::{Ollama, Said, Wish};
use crate::replay::Replay;
use crate::shelf::{Lesson, Progress};
use synapse_protocol::local::{Certainty, Claim};

/// How many times the question is asked. The first is the reply that is shown.
pub const RUNS: usize = 5;
/// How long each reply may be.
const REPLY: usize = 160;
/// How long an answer to a yes-or-no question may be.
const WORD: usize = 1;
/// A sentence shorter than this is not a claim worth marking.
const SHORTEST: usize = 4;

/// Splits a reply into sentences, keeping only ones long enough to be a claim.
fn sentences(reply: &str) -> Vec<(String, std::ops::Range<usize>)> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut letters = 0;
    let mut chars = reply.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        let ends = matches!(c, '.' | '!' | '?' | '\n');
        // "e.g." and "3.5" do not end a sentence: only one letter or digit came before the dot.
        let abbreviation = c == '.' && letters < 2;
        if c.is_alphanumeric() {
            letters += 1;
        } else if ends {
            letters = 0;
        }
        if ends && chars.peek().is_none_or(|(_, n)| n.is_whitespace()) && !abbreviation {
            let end = at + c.len_utf8();
            let piece = &reply[start..end];
            if piece.split_whitespace().count() >= SHORTEST {
                let lead = piece.len() - piece.trim_start().len();
                let tail = piece.len() - piece.trim_end().len();
                out.push((piece.trim().to_string(), start + lead..end - tail));
            }
            start = end;
        }
    }
    let piece = &reply[start..];
    if piece.split_whitespace().count() >= SHORTEST {
        let lead = piece.len() - piece.trim_start().len();
        out.push((piece.trim().to_string(), start + lead..reply.len()));
    }
    out
}

/// Writes one reply and gives back only its words.
pub fn say_once(
    ollama: &Ollama,
    replay: &mut Replay,
    lesson: &Lesson,
    model: &str,
    question: &str,
    seed: usize,
    most: usize,
) -> Result<String> {
    Ok(say(ollama, replay, lesson, model, question, seed, most)?.0)
}

/// How much two replies say the same thing, read both ways round so neither comes first.
pub fn how_alike(
    ollama: &Ollama,
    replay: &mut Replay,
    lesson: &Lesson,
    model: &str,
    one: &str,
    other: &str,
) -> Result<f32> {
    let asked = |passage: &str, statement: &str| {
        format!(
            "Here are two answers to the same question.\n\nA: {passage}\n\nB: {statement}\n\nWould someone reading A and B get the same information? Answer with one word, Yes or No."
        )
    };
    let forwards = how_sure(ollama, replay, lesson, model, &asked(one, other))?;
    let backwards = how_sure(ollama, replay, lesson, model, &asked(other, one))?;
    Ok((forwards + backwards) / 2.0)
}

/// Writes one reply, and the chance the model gave each token of it.
fn say(
    ollama: &Ollama,
    replay: &mut Replay,
    lesson: &Lesson,
    model: &str,
    question: &str,
    seed: usize,
    most: usize,
) -> Result<(String, Vec<(String, f32)>)> {
    let wish = asking(replay, lesson, model, question, seed, most)?;
    written(ollama, &wish)
}

/// Lays out one question. Needs the replay, so it is kept apart from the asking.
fn asking(
    replay: &mut Replay,
    lesson: &Lesson,
    model: &str,
    question: &str,
    seed: usize,
    most: usize,
) -> Result<Wish> {
    let prompt = Prompt::new(replay, lesson.about.style, question, false)?;
    Ok(Wish {
        model: model.into(),
        prompt: prompt.text,
        most,
        seed: Some(seed),
    })
}

/// Has the model write one reply, keeping how likely each word was.
fn written(ollama: &Ollama, wish: &Wish) -> Result<(String, Vec<(String, f32)>)> {
    let mut text = String::new();
    let mut tokens = Vec::new();
    ollama.write(wish, |said| {
        if let Said::Token(written) = said {
            let piece = String::from_utf8_lossy(&written.piece).into_owned();
            text.push_str(&piece);
            tokens.push((piece, written.chance));
        }
        true
    })?;
    Ok((text, tokens))
}

/// Asks the model a yes-or-no question and reads how sure it was, from the tokens it weighed in
/// first place rather than from the word it happened to pick.
/// Lays out one Yes-or-No question. This is the part that needs the replay, so it is kept apart
/// from the asking, which does not and can therefore be done many at a time.
fn judging(replay: &mut Replay, lesson: &Lesson, model: &str, question: &str) -> Result<Wish> {
    let prompt = Prompt::new(replay, lesson.about.style, question, false)?;
    Ok(Wish {
        model: model.into(),
        prompt: prompt.text,
        most: WORD,
        seed: Some(1),
    })
}

/// Asks one laid-out question and reads how far it leans to Yes.
fn leaning(ollama: &Ollama, wish: &Wish) -> Result<f32> {
    let mut weighed: Vec<(String, f32)> = Vec::new();
    let mut picked = (String::new(), 0.0);
    ollama.write(wish, |said| {
        if let Said::Token(written) = said {
            picked = (
                String::from_utf8_lossy(&written.piece).into_owned(),
                written.chance,
            );
            weighed = written.next;
        }
        true
    })?;
    let weight = |want: &str| -> f32 {
        let from_list: f32 = (weighed.iter())
            .filter(|(token, _)| token.trim().to_lowercase().starts_with(want))
            .map(|(_, chance)| *chance)
            .sum();
        let from_pick = if picked.0.trim().to_lowercase().starts_with(want) {
            picked.1
        } else {
            0.0
        };
        from_list.max(from_pick)
    };
    let (yes, no) = (weight("yes"), weight("no"));
    // When it said neither, there is nothing to read, so call it an even split.
    Ok(if yes + no < 1e-6 {
        0.5
    } else {
        yes / (yes + no)
    })
}

fn how_sure(
    ollama: &Ollama,
    replay: &mut Replay,
    lesson: &Lesson,
    model: &str,
    question: &str,
) -> Result<f32> {
    let wish = judging(replay, lesson, model, question)?;
    leaning(ollama, &wish)
}

/// Asks many laid-out questions at once. Ollama keeps several slots, so these go together rather
/// than one after another; where it keeps only one, this behaves as asking them in turn did.
fn all_at_once<T: Send>(
    wishes: &[Wish],
    each: impl Fn(&Wish) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let at_once = std::thread::available_parallelism().map_or(4, |n| n.get().min(8));
    let next = AtomicUsize::new(0);
    let trouble = Mutex::new(None);
    let found: Vec<Mutex<Option<T>>> = wishes.iter().map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..at_once.min(wishes.len().max(1)) {
            scope.spawn(|| {
                loop {
                    let at = next.fetch_add(1, Ordering::Relaxed);
                    let Some(wish) = wishes.get(at) else { return };
                    match each(wish) {
                        Ok(value) => *found[at].lock().unwrap() = Some(value),
                        Err(error) => {
                            *trouble.lock().unwrap() = Some(error);
                            return;
                        }
                    }
                }
            });
        }
    });
    if let Some(error) = trouble.into_inner().unwrap() {
        return Err(error);
    }
    (found.into_iter())
        .map(|one| {
            one.into_inner()
                .unwrap()
                .context("a question went unanswered")
        })
        .collect()
}

/// Asks the question several times over and marks each claim of the first reply.
pub fn measure(
    ollama: &Ollama,
    replay: &mut Replay,
    lesson: &Lesson,
    model: &str,
    question: &str,
    report: Progress,
) -> Result<Certainty> {
    ensure!(!question.trim().is_empty(), "there is no question to ask");
    let mut replies = Vec::new();
    // The same question, laid out once for each run, then all asked together.
    let mut wanted = Vec::new();
    for run in 0..RUNS {
        wanted.push(asking(replay, lesson, model, question, run + 1, REPLY)?);
    }
    report(1.0 / (RUNS + 2) as f32)?;
    replies.extend(all_at_once(&wanted, |wish| written(ollama, wish))?);
    let (shown, tokens) = replies.first().context("it wrote nothing")?.clone();
    let others: Vec<&String> = replies[1..].iter().map(|(text, _)| text).collect();

    // Where each token of the shown reply sits, so a claim's own tokens can be found again.
    let mut spans = Vec::new();
    let mut at = 0;
    for (piece, chance) in &tokens {
        spans.push((at..at + piece.len(), *chance));
        at += piece.len();
    }

    let found = sentences(&shown);
    // Lay every question out first. Only this needs the replay, and only one thread may use it;
    // the asking that follows needs nothing of the sort, so it can all go at once.
    let backing = |other: &str, sentence: &str| {
        format!(
            "Passage:\n{other}\n\nStatement: \"{sentence}\"\n\nIs the statement supported by the passage? Answer with one word, Yes or No."
        )
    };
    let against = |other: &str, sentence: &str| {
        format!(
            "Passage:\n{other}\n\nStatement: \"{sentence}\"\n\nDoes the passage contradict the statement? Answer with one word, Yes or No."
        )
    };
    let taste = |sentence: &str| {
        format!(
            "\"{sentence}\"\n\nIs that sentence an opinion or a feeling, rather than a claim about the world that could be checked? Answer with one word, Yes or No."
        )
    };
    let mut wishes = Vec::new();
    for (sentence, _) in &found {
        for other in &others {
            // Asked apart, because a claim that simply did not come up again is not the same as
            // a claim the model took back.
            wishes.push(judging(replay, lesson, model, &backing(other, sentence))?);
            wishes.push(judging(replay, lesson, model, &against(other, sentence))?);
        }
        // Whether it is a matter of taste. Reported on its own, never counted towards truth.
        wishes.push(judging(replay, lesson, model, &taste(sentence))?);
    }
    report(RUNS as f32 / (RUNS + 2) as f32)?;
    let answers = all_at_once(&wishes, |wish| leaning(ollama, wish))?;

    let each = others.len() * 2 + 1;
    let mut claims = Vec::new();
    for (index, (sentence, where_it_is)) in found.iter().enumerate() {
        report((RUNS as f32 + index as f32 / found.len().max(1) as f32) / (RUNS + 2) as f32)?;
        // How sure the model was of these very words, as it wrote them.
        let mine = (spans.iter())
            .filter(|(span, _)| span.start < where_it_is.end && span.end > where_it_is.start);
        let mut sure = 0.0;
        let mut counted = 0;
        for (_, chance) in mine {
            sure += chance;
            counted += 1;
        }
        let sure = if counted == 0 {
            0.0
        } else {
            sure / counted as f32
        };

        let ours = answers.get(index * each..(index + 1) * each).unwrap_or(&[]);
        let share = others.len().max(1) as f32;
        let mut agreed = 0.0;
        let mut differed = 0.0;
        for at in 0..others.len() {
            agreed += ours.get(at * 2).copied().unwrap_or(0.0) / share;
            differed += ours.get(at * 2 + 1).copied().unwrap_or(0.0) / share;
        }
        let opinion = ours.last().copied().unwrap_or(0.5);
        claims.push(Claim {
            text: sentence.clone(),
            agreed,
            differed,
            sure,
            opinion,
        });
    }
    report(1.0)?;
    Ok(Certainty {
        question: question.into(),
        reply: shown,
        claims,
        runs: RUNS as u32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(reply: &str) -> Vec<String> {
        sentences(reply).into_iter().map(|(t, _)| t).collect()
    }

    #[test]
    fn a_claim_knows_where_its_own_words_are() {
        let reply = "The sky is blue today. Birds can fly away home.";
        let found = sentences(reply);
        assert_eq!(found.len(), 2);
        for (text, span) in &found {
            assert_eq!(&reply[span.clone()], text, "{span:?}");
        }
    }

    #[test]
    fn a_reply_is_cut_into_claims() {
        let found = texts("The sky is blue. It rains a lot here! Why? Yes.\nBirds can fly away.");
        assert_eq!(
            found,
            [
                "The sky is blue.",
                "It rains a lot here!",
                "Birds can fly away."
            ]
        );
        // Too short to be a claim.
        assert!(texts("No.").is_empty());
        assert!(texts("").is_empty());
    }

    #[test]
    fn a_number_does_not_end_a_sentence() {
        let found = texts("It weighs 3.5 kilograms in total. That is heavy for a bird.");
        assert_eq!(found.len(), 2, "{found:?}");
        assert!(found[0].contains("3.5"));
    }

    #[test]
    fn the_last_sentence_counts_even_unfinished() {
        let found = texts("The first one is here. The second one was cut off");
        assert_eq!(found.len(), 2);
        assert_eq!(found[1], "The second one was cut off");
    }
}
