use serde_json::Value;
use std::collections::HashMap;
const L: usize = 30;
const D: usize = 576;
const F: usize = 1536;
const H: usize = 9;
const V: usize = 49152;
const T: usize = 512;
struct R<'a> {
    b: &'a [u8],
    p: usize,
}
impl<'a> R<'a> {
    fn n(&mut self, n: usize) -> &'a [u8] {
        let r = &self.b[self.p..self.p + n];
        self.p += n;
        r
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.n(4).try_into().unwrap())
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.n(8).try_into().unwrap())
    }
    fn s(&mut self) -> String {
        let n = self.u64() as usize;
        String::from_utf8(self.n(n).to_vec()).unwrap()
    }
    fn val(&mut self, t: u32) -> Vec<String> {
        match t {
            0 | 1 | 7 => vec![self.n(1)[0].to_string()],
            2 | 3 => {
                self.n(2);
                vec![]
            }
            4 | 5 => vec![self.u32().to_string()],
            6 => vec![f32::from_bits(self.u32()).to_string()],
            8 => vec![self.s()],
            10 | 11 => vec![self.u64().to_string()],
            12 => {
                self.n(8);
                vec![]
            }
            9 => {
                let e = self.u32();
                let n = self.u64();
                (0..n).flat_map(|_| self.val(e)).collect()
            }
            _ => panic!(),
        }
    }
}
fn half(h: u16) -> f32 {
    let s = if h >> 15 == 1 { -1. } else { 1. };
    let e = ((h >> 10) & 31) as i32;
    let m = (h & 1023) as f32;
    s * if e > 0 {
        (1. + m / 1024.) * 2f32.powi(e - 15)
    } else {
        m / 1024. * 2f32.powi(-14)
    }
}
struct Tn {
    off: usize,
    dims: Vec<u64>,
    ty: u32,
}
struct M {
    b: Vec<u8>,
    t: HashMap<String, Tn>,
    hf: Vec<f32>,
    tokens: Vec<String>,
    ids: HashMap<String, u32>,
    rank: HashMap<(String, String), usize>,
    re: fancy_regex::Regex,
    num: fancy_regex::Regex,
    b2c: Vec<char>,
}
impl M {
    fn new(b: Vec<u8>) -> M {
        let mut r = R { b: &b, p: 0 };
        assert_eq!(r.n(4), b"GGUF");
        println!("gguf v{}", r.u32());
        let nt = r.u64();
        let nk = r.u64();
        let mut kv = HashMap::new();
        for _ in 0..nk {
            let k = r.s();
            let t = r.u32();
            let v = r.val(t);
            if v.len() == 1 && v[0].len() < 60 {
                println!("  {k} = {:?}", v[0])
            }
            kv.insert(k, v);
        }
        let mut t = HashMap::new();
        for _ in 0..nt {
            let n = r.s();
            let nd = r.u32();
            let dims = (0..nd).map(|_| r.u64()).collect();
            let ty = r.u32();
            let off = r.u64() as usize;
            t.insert(n, Tn { off, dims, ty });
        }
        let al: usize = kv
            .get("general.alignment")
            .map(|v| v[0].parse().unwrap())
            .unwrap_or(32);
        let base = r.p.div_ceil(al) * al;
        for x in t.values_mut() {
            x.off += base
        }
        println!("tensors {nt} align {al}");
        let mut c: HashMap<String, usize> = HashMap::new();
        for (n, x) in &t {
            *c.entry(format!(
                "{} ty{} {:?}",
                n.split('.')
                    .skip(if n.starts_with("blk") { 2 } else { 0 })
                    .collect::<Vec<_>>()
                    .join("."),
                x.ty,
                x.dims
            ))
            .or_default() += 1
        }
        println!("{c:#?}");
        let tokens = kv.remove("tokenizer.ggml.tokens").unwrap();
        let mg = kv.remove("tokenizer.ggml.merges").unwrap();
        println!("tokens {} merges {}", tokens.len(), mg.len());
        println!("specials {:?} | 17={}", &tokens[..17], tokens[17]);
        let tt = &kv["tokenizer.ggml.token_type"];
        println!(
            "nonnormal types: {:?}",
            tt.iter()
                .enumerate()
                .filter(|x| x.1 != "1")
                .map(|x| x.0)
                .collect::<Vec<_>>()
        );
        let ids = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let rank = mg
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let (a, b) = m.split_once(' ').unwrap();
                ((a.into(), b.into()), i)
            })
            .collect();
        let mut e = 0;
        let b2c = (0..256u32)
            .map(|b| {
                if (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174 {
                    char::from_u32(b).unwrap()
                } else {
                    e += 1;
                    char::from_u32(255 + e).unwrap()
                }
            })
            .collect();
        M {
            hf: (0..=65535u16).map(half).collect(),
            t,
            tokens,
            ids,
            rank,
            b2c,
            num: fancy_regex::Regex::new(r"\p{N}").unwrap(),
            re: fancy_regex::Regex::new(
                r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
            )
            .unwrap(),
            b,
        }
    }
    fn enc(&self, s: &str) -> Vec<u32> {
        let mut ps = vec![];
        let mut l = 0;
        let words = |x: &str, ps: &mut Vec<String>| {
            for m in self.re.find_iter(x) {
                ps.push(m.unwrap().as_str().into())
            }
        };
        for m in self.num.find_iter(s) {
            let m = m.unwrap();
            words(&s[l..m.start()], &mut ps);
            ps.push(m.as_str().into());
            l = m.end()
        }
        words(&s[l..], &mut ps);
        let mut o = vec![];
        for w in ps {
            let mut v: Vec<String> = w
                .bytes()
                .map(|b| self.b2c[b as usize].to_string())
                .collect();
            while let Some((_, i)) = (0..v.len().saturating_sub(1))
                .filter_map(|i| {
                    self.rank
                        .get(&(v[i].clone(), v[i + 1].clone()))
                        .map(|r| (*r, i))
                })
                .min()
            {
                let x = v.remove(i + 1);
                v[i].push_str(&x)
            }
            o.extend(v.iter().map(|x| self.ids[x]))
        }
        o
    }
    fn chat(&self, u: &str, first: bool) -> (Vec<u32>, Vec<u8>) {
        let mut i = vec![];
        if first {
            i.push(1);
            i.extend(self.enc(
                "system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face",
            ));
            i.push(2);
            i.extend(self.enc("\n"))
        }
        i.push(1);
        i.extend(self.enc("user\n"));
        let mut r = vec![0; i.len()];
        let e = self.enc(u);
        r.extend(vec![1; e.len()]);
        i.extend(e);
        i.push(2);
        i.extend(self.enc("\n"));
        i.push(1);
        i.extend(self.enc("assistant\n"));
        r.resize(i.len(), 0);
        (i, r)
    }
    fn h(&self, o: usize) -> f32 {
        self.hf[u16::from_le_bytes([self.b[o], self.b[o + 1]]) as usize]
    }
    fn f32s(&self, n: &str) -> Vec<f32> {
        let o = self.t[n].off;
        (0..D)
            .map(|i| f32::from_le_bytes(self.b[o + 4 * i..o + 4 * i + 4].try_into().unwrap()))
            .collect()
    }
    fn mul(&self, n: &str, x: &[f32]) -> Vec<f32> {
        let t = &self.t[n];
        let c = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        assert_eq!(c, x.len());
        let mut q = vec![0i8; c];
        let mut s = vec![0f32; c / 32];
        let mut sm = vec![0i32; c / 32];
        for b in 0..c / 32 {
            let k = &x[b * 32..b * 32 + 32];
            let mx = k.iter().fold(0f32, |a, v| a.max(v.abs()));
            s[b] = mx / 127.;
            for i in 0..32 {
                let v = if mx > 0. {
                    (k[i] / s[b]).round_ties_even() as i8
                } else {
                    0
                };
                q[b * 32 + i] = v;
                sm[b] += v as i32
            }
        }
        let bs = if t.ty == 3 { 20 } else { 34 };
        let mut o = t.off;
        (0..rows)
            .map(|_| {
                let mut y = 0f32;
                for b in 0..c / 32 {
                    let d = self.h(o);
                    let q = &q[b * 32..b * 32 + 32];
                    let mut k = 0i32;
                    if bs == 20 {
                        let w = &self.b[o + 4..o + 20];
                        for i in 0..16 {
                            k += (w[i] & 15) as i32 * q[i] as i32
                                + (w[i] >> 4) as i32 * q[i + 16] as i32
                        }
                        y += s[b] * (d * k as f32 + self.h(o + 2) * sm[b] as f32)
                    } else {
                        let w = &self.b[o + 2..o + 34];
                        for i in 0..32 {
                            k += w[i] as i8 as i32 * q[i] as i32
                        }
                        y += s[b] * d * k as f32
                    }
                    o += bs
                }
                y
            })
            .collect()
    }
    fn row8(&self, r: usize) -> Vec<f32> {
        let o = self.t["token_embd.weight"].off + r * D / 32 * 34;
        (0..D)
            .map(|i| {
                let p = o + i / 32 * 34;
                self.h(p) * (self.b[p + 2 + i % 32] as i8) as f32
            })
            .collect()
    }
    fn down(&self, l: usize, r: usize, c: usize) -> f32 {
        let o = self.t[&format!("blk.{l}.ffn_down.weight")].off + (r * F + c) / 32 * 20;
        let i = c % 32;
        let w = self.b[o + 4 + i % 16];
        self.h(o) * (if i < 16 { w & 15 } else { w >> 4 }) as f32 + self.h(o + 2)
    }
    fn head(&self, x: &[f32]) -> Vec<f32> {
        self.mul(
            "token_embd.weight",
            &norm(x, &self.f32s("output_norm.weight")),
        )
    }
}
fn norm(x: &[f32], w: &[f32]) -> Vec<f32> {
    let s = 1. / (x.iter().map(|v| v * v).sum::<f32>() / D as f32 + 1e-5).sqrt();
    x.iter().zip(w).map(|(a, b)| a * s * b).collect()
}
fn rope(x: &mut [f32], p: usize) {
    for h in x.chunks_mut(64) {
        for i in 0..32 {
            let a = p as f32 * 100000f32.powf(-2. * i as f32 / 64.);
            let (s, c) = a.sin_cos();
            let (u, v) = (h[2 * i], h[2 * i + 1]);
            h[2 * i] = u * c - v * s;
            h[2 * i + 1] = u * s + v * c
        }
    }
}
struct S {
    k: Vec<Vec<Vec<f32>>>,
    v: Vec<Vec<Vec<f32>>>,
    act: Vec<Vec<f32>>,
    att: Vec<Vec<f32>>,
    hn: Vec<f32>,
    res: Vec<Vec<f32>>,
    gain: Vec<f32>,
    lg: Vec<f32>,
}
impl S {
    fn new() -> S {
        S {
            k: vec![vec![]; L],
            v: vec![vec![]; L],
            act: vec![vec![]; L],
            att: vec![vec![]; L * H],
            hn: vec![0.; L * H],
            res: vec![vec![]; L + 1],
            gain: vec![1.; L * F],
            lg: vec![],
        }
    }
    fn fw(&mut self, m: &M, tok: u32, want: bool) {
        let pos = self.k[0].len();
        assert!(pos < T);
        let mut x = m.row8(tok as usize);
        self.res[0] = x.clone();
        for l in 0..L {
            let n = |s: &str| format!("blk.{l}.{s}.weight");
            let t = norm(&x, &m.f32s(&n("attn_norm")));
            let mut q = m.mul(&n("attn_q"), &t);
            let mut k = m.mul(&n("attn_k"), &t);
            let v = m.mul(&n("attn_v"), &t);
            rope(&mut q, pos);
            rope(&mut k, pos);
            self.k[l].push(k);
            self.v[l].push(v);
            let mut z = vec![0f32; D];
            for h in 0..H {
                let kv = h / 3 * 64;
                let mut w: Vec<f32> = self.k[l]
                    .iter()
                    .map(|k| (0..64).map(|i| q[h * 64 + i] * k[kv + i]).sum::<f32>() / 8.)
                    .collect();
                let mx = w.iter().cloned().fold(f32::MIN, f32::max);
                let mut s = 0.;
                for a in &mut w {
                    *a = (*a - mx).exp();
                    s += *a
                }
                for a in &mut w {
                    *a /= s
                }
                for (p, a) in w.iter().enumerate() {
                    for i in 0..64 {
                        z[h * 64 + i] += a * self.v[l][p][kv + i]
                    }
                }
                self.hn[l * H + h] = z[h * 64..h * 64 + 64]
                    .iter()
                    .map(|a| a * a)
                    .sum::<f32>()
                    .sqrt();
                self.att[l * H + h] = w
            }
            for (a, b) in x.iter_mut().zip(m.mul(&n("attn_output"), &z)) {
                *a += b
            }
            let t = norm(&x, &m.f32s(&n("ffn_norm")));
            let g = m.mul(&n("ffn_gate"), &t);
            let u = m.mul(&n("ffn_up"), &t);
            let a: Vec<f32> = (0..F)
                .map(|i| g[i] / (1. + (-g[i]).exp()) * u[i] * self.gain[l * F + i])
                .collect();
            for (a, b) in x.iter_mut().zip(m.mul(&n("ffn_down"), &a)) {
                *a += b
            }
            self.act[l] = a;
            self.res[l + 1] = x.clone()
        }
        if want {
            self.lg = m.head(&x)
        }
    }
}
fn top(l: &[f32], k: usize) -> Vec<usize> {
    let mut i: Vec<usize> = (0..l.len()).collect();
    i.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
    i.truncate(k);
    i
}
fn prob(l: &[f32], i: usize) -> f64 {
    let mx = l[top(l, 1)[0]];
    ((l[i] - mx) as f64).exp() / l.iter().map(|x| ((x - mx) as f64).exp()).sum::<f64>()
}
fn ids(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}
fn fs(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}
fn l2(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}
fn mr(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs() / b.abs().max(1e-6))
        .fold(0., f32::max)
}
fn ma(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f32::max)
}
fn main() {
    let fx = std::env::args().nth(2).unwrap();
    let j = |n: &str| -> Value {
        serde_json::from_slice(&std::fs::read(format!("{fx}/{n}.json")).unwrap()).unwrap()
    };
    let m = M::new(std::fs::read(std::env::args().nth(1).unwrap()).unwrap());
    for c in j("tokenizer").as_array().unwrap() {
        let a = m.enc(c["text"].as_str().unwrap());
        let ok = a == ids(&c["ids"]);
        println!("tok {ok} {}", c["text"]);
        if !ok {
            println!("   got {a:?}")
        }
    }
    let c = j("chat_template");
    for (k, t, f) in [
        ("first", "What is 12 plus 30?", true),
        ("followup", "And 5 more?", false),
    ] {
        let (a, r) = m.chat(t, f);
        println!(
            "chat {k} {} {}",
            a == ids(&c[k]["ids"]),
            r.iter().map(|x| *x as u32).collect::<Vec<_>>() == ids(&c[k]["role"])
        )
    }
    let (fw, lc, at) = (j("forward"), j("llama_cpp_forward"), j("attribution"));
    let on = m.f32s("output_norm.weight");
    let mut mean = vec![0f64; D];
    for r in 0..V {
        for (a, b) in mean.iter_mut().zip(m.row8(r)) {
            *a += b as f64 / V as f64
        }
    }
    for n in 0..4 {
        let f = &fw[n];
        let (i, _) = m.chat(f["text"].as_str().unwrap(), true);
        print!("\n== {} ids {}", f["text"], i == ids(&f["ids"]));
        let mut s = S::new();
        for (k, t) in i.iter().enumerate() {
            s.fw(&m, *t, k + 1 == i.len())
        }
        let tp = top(&s.lg, 10);
        for (nm, x) in [("fixture", f), ("llama", &lc[n])] {
            let t = x["top10"].as_array().unwrap();
            let id: Vec<usize> = t
                .iter()
                .map(|x| x["id"].as_u64().unwrap() as usize)
                .collect();
            let l: Vec<f32> = t
                .iter()
                .map(|x| x["logit"].as_f64().unwrap() as f32)
                .collect();
            println!(
                "\n {nm}: maxdiff {:.3} overlap {} top1 {} margin {:.3}",
                id.iter()
                    .zip(&l)
                    .map(|(i, l)| (s.lg[*i] - l).abs())
                    .fold(0., f32::max),
                id.iter().filter(|x| tp.contains(x)).count(),
                tp[0] == id[0],
                l[0] - l[1]
            )
        }
        println!(
            " actL2 rel {:.4}",
            mr(
                &s.act.iter().map(|a| l2(a)).collect::<Vec<_>>(),
                &fs(&f["actL2"])
            )
        );
        let tn = f["topNeurons"].as_array().unwrap();
        println!(
            " top20 rel {:.4}",
            tn.iter()
                .map(|x| {
                    let a = x["act"].as_f64().unwrap() as f32;
                    (s.act[x["layer"].as_u64().unwrap() as usize]
                        [x["neuron"].as_u64().unwrap() as usize]
                        - a)
                        .abs()
                        / a.abs()
                })
                .fold(0., f32::max)
        );
        println!(
            " headNorm rel {:.4}  att0 abs {:.4} self abs {:.4} resL2 rel {:.4}",
            mr(&s.hn, &fs(&f["headNorm"])),
            ma(
                &s.att.iter().map(|a| a[0]).collect::<Vec<_>>(),
                &fs(&f["attentionToPosition0"])
            ),
            ma(
                &s.att.iter().map(|a| *a.last().unwrap()).collect::<Vec<_>>(),
                &fs(&f["attentionToSelf"])
            ),
            mr(
                &s.res.iter().map(|a| l2(a)).collect::<Vec<_>>(),
                &fs(&f["residualL2"])
            )
        );
        for x in f["lens"].as_array().unwrap() {
            let l = m.head(&s.res[x["layer"].as_u64().unwrap() as usize]);
            let t = top(&l, 1)[0];
            print!(
                " lens{} {}/{} {:.3}/{:.3};",
                x["layer"],
                t,
                x["id"],
                prob(&l, t),
                x["p"].as_f64().unwrap()
            )
        }
        let a = &at[n];
        let tg = a["token"].as_u64().unwrap() as usize;
        let r = &s.res[30];
        let sc = 1. / (r.iter().map(|x| x * x).sum::<f32>() / D as f32 + 1e-5).sqrt();
        let e = m.row8(tg);
        let u: Vec<f64> = (0..D)
            .map(|i| (e[i] as f64 - mean[i]) * on[i] as f64 * sc as f64)
            .collect();
        let dot = |x: &[f32]| -> f64 { x.iter().zip(&u).map(|(a, b)| *a as f64 * b).sum() };
        let mut ne = vec![];
        let (mut ml, mut al) = (vec![], vec![]);
        for l in 0..L {
            let mut c = vec![0f64; F];
            for r in 0..D {
                for i in 0..F {
                    c[i] += m.down(l, r, i) as f64 * u[r]
                }
            }
            for i in 0..F {
                c[i] *= s.act[l][i] as f64;
                ne.push((c[i], l, i))
            }
            let sm: f64 = c.iter().sum();
            ml.push(sm as f32);
            al.push((dot(&s.res[l + 1]) - dot(&s.res[l]) - sm) as f32)
        }
        ne.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
        let tn = a["topNeurons"].as_array().unwrap();
        println!(
            "\n attr tgt {tg} top1? {} embed {:.4}/{} total {:.4}/{} identity {:.2e} mlp abs {:.4} attn abs {:.4}",
            tp[0] == tg,
            dot(&s.res[0]),
            a["embedding"],
            dot(r),
            a["total"],
            (dot(&s.res[0]) + ml.iter().chain(&al).map(|x| *x as f64).sum::<f64>() - dot(r)).abs(),
            ma(&ml, &fs(&a["mlpByLayer"])),
            ma(&al, &fs(&a["attentionByLayer"]))
        );
        println!(
            " got {:?}\n fix {:?}",
            ne[..10]
                .iter()
                .map(|x| format!("{}/{} {:.3}", x.1, x.2, x.0))
                .collect::<Vec<_>>(),
            tn.iter()
                .map(|x| format!(
                    "{}/{} {:.3}",
                    x["layer"],
                    x["neuron"],
                    x["contribution"].as_f64().unwrap()
                ))
                .collect::<Vec<_>>()
        );
    }
    for x in j("pushes").as_array().unwrap() {
        for (k, sg) in [("toward", 1f32), ("away", -1.)] {
            let c: Vec<f32> = (0..D)
                .map(|r| {
                    m.down(
                        x["layer"].as_u64().unwrap() as usize,
                        r,
                        x["neuron"].as_u64().unwrap() as usize,
                    ) * sg
                        * on[r]
                })
                .collect();
            let t = top(&m.mul("token_embd.weight", &c), 8);
            println!(
                "push {k} exact {} {:?}",
                t.iter().map(|x| *x as u32).collect::<Vec<_>>() == ids(&x[k]),
                t
            )
        }
    }
    let mp: Value =
        serde_json::from_slice(&std::fs::read(std::env::args().nth(3).unwrap()).unwrap()).unwrap();
    let (mut ar, mut ch) = (vec![], vec![]);
    for l in mp.as_array().unwrap() {
        ar.extend(ids(&l["area"]));
        ch.extend(ids(&l["choosy"]))
    }
    for a in 0..7 {
        print!(
            "area{a}: {} sil {}; ",
            ar.iter().filter(|x| **x == a).count(),
            ar.iter()
                .zip(&ch)
                .filter(|x| *x.0 == a && *x.1 > 127)
                .count()
        )
    }
    println!();
    for g in j("generate").as_array().unwrap() {
        let mut s = S::new();
        let si = ids(&g["silenced"]);
        for i in 0..L * F {
            if si.contains(&ar[i]) && ch[i] > 127 {
                s.gain[i] = 0.
            }
        }
        let p = m.chat(g["text"].as_str().unwrap(), true).0;
        let same = p == ids(&g["promptIds"]);
        for (k, t) in p.iter().enumerate() {
            s.fw(&m, *t, k + 1 == p.len())
        }
        let o = ids(&g["ids"]);
        let (mut mx, mut ag) = (0f32, 0);
        for (k, t) in o.iter().enumerate() {
            let mut l = s.lg.clone();
            let rc: std::collections::HashSet<u32> =
                o[k.saturating_sub(40)..k].iter().cloned().collect();
            for r in rc {
                l[r as usize] += 0.75f32.ln()
            }
            l[0] = f32::MIN;
            let b = top(&l, 1)[0];
            if b == *t as usize {
                ag += 1
            }
            mx = mx.max(l[b] - l[*t as usize]);
            s.fw(&m, *t, true)
        }
        println!(
            "gen {} sil {si:?} prompt {same} n {} agree {:.1}% maxgap {mx:.3} | {}",
            g["text"],
            o.len(),
            100. * ag as f32 / o.len() as f32,
            g["reply"]
                .as_str()
                .unwrap()
                .chars()
                .take(60)
                .collect::<String>()
                .replace('\n', "/")
        )
    }
}
