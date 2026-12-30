//! The parts of llama.cpp that the replay needs, loaded from its released libraries.
//!
//! All `unsafe` code of this crate is here and in confine.rs. The layouts below belong to release [`RELEASE`] only.

use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;
use std::ptr::{null, null_mut};
use std::sync::{Mutex, PoisonError};

use anyhow::{Context as _, Result, bail, ensure};
use libloading::Library;

pub const RELEASE: &str = "b13728";

const FLOAT: i32 = 0;
const INTEGER: i32 = 26;

/// `ggml_tensor`
#[repr(C)]
struct RawTensor {
    kind: i32,
    buffer: *mut c_void,
    size: [i64; 4],
    /// Bytes from one element to the next, in each direction.
    stride: [usize; 4],
    op: i32,
    op_params: [i32; 16],
    flags: i32,
    sources: [*mut c_void; 10],
    view_source: *mut c_void,
    view_offset: usize,
    data: *mut c_void,
    name: [c_char; 64],
}

/// `llama_model_params`
#[repr(C)]
struct ModelParams {
    devices: *mut c_void,
    buffer_overrides: *const c_void,
    gpu_layers: i32,
    split_mode: i32,
    load_mode: i32,
    lazy_mode: i32,
    main_gpu: i32,
    tensor_split: *const f32,
    progress: *const c_void,
    progress_data: *mut c_void,
    overrides: *const c_void,
    flags: [bool; 6],
}

/// Its place in [`ModelParams::flags`].
const USE_EXTRA_BUFFERS: usize = 2;

/// `ggml_type_traits`
#[repr(C)]
struct Kind {
    name: *const c_char,
    block: i64,
    interleave: i64,
    /// Bytes in a block.
    size: usize,
    packed: bool,
    to_numbers: Option<unsafe extern "C" fn(*const c_void, *mut f32, i64)>,
    from_numbers: *const c_void,
}

/// `GGML_TYPE_COUNT`
const KINDS: i32 = 144;

type Watch = unsafe extern "C" fn(*const RawTensor, bool, *mut c_void) -> bool;

/// `llama_context_params`
#[repr(C)]
struct ContextParams {
    context: u32,
    batch: u32,
    micro_batch: u32,
    sequences: u32,
    snapshots: u32,
    outputs: u32,
    outputs_each: u32,
    threads: i32,
    threads_batch: i32,
    context_type: i32,
    rope_type: i32,
    pooling: i32,
    attention: i32,
    flash_attention: i32,
    rope: [f32; 6],
    original_context: u32,
    watch: Option<Watch>,
    watch_data: *mut c_void,
    key_type: i32,
    value_type: i32,
    expert_cache: usize,
    expert_cache_share: f32,
    offload_folder: *const c_char,
    abort: *const c_void,
    abort_data: *mut c_void,
    embeddings: bool,
    offload_attention: bool,
    no_timing: bool,
    offload_operations: bool,
    full_window: bool,
    unified: bool,
    samplers: *mut c_void,
    sampler_count: usize,
    other: *mut c_void,
}

/// `llama_batch`
#[repr(C)]
struct Batch {
    count: i32,
    token: *const i32,
    embedding: *const f32,
    position: *const i32,
    sequence_count: *const i32,
    sequences: *const *const i32,
    outputs: *const i8,
}

/// Declares the functions, and loads each one by its name.
macro_rules! functions {
    ($($library:ident { $($name:ident($($argument:ty),* $(,)?) $(-> $result:ty)?;)* })*) => {
        struct Functions {
            $($($name: unsafe extern "C" fn($($argument),*) $(-> $result)?,)*)*
        }

        impl Functions {
            /// # Safety
            /// The libraries must be of release [`RELEASE`], and outlive the result.
            unsafe fn load($($library: &Library),*) -> Result<Self> {
                Ok(Self {
                    $($($name: *unsafe { $library.get(concat!(stringify!($name), "\0").as_bytes()) }?,)*)*
                })
            }
        }
    };
}

functions! {
    base {
        ggml_backend_tensor_get(*const RawTensor, *mut c_void, usize, usize);
        ggml_nbytes(*const RawTensor) -> usize;
        ggml_get_type_traits(i32) -> *const Kind;
    }
    backends {
        ggml_backend_load_all_from_path(*const c_char);
    }
    llama {
        llama_backend_init();
        llama_log_set(unsafe extern "C" fn(i32, *const c_char, *mut c_void), *mut c_void);
        llama_model_default_params() -> ModelParams;
        llama_model_load_from_file(*const c_char, ModelParams) -> *mut c_void;
        llama_model_free(*mut c_void);
        llama_model_n_layer(*const c_void) -> i32;
        llama_model_get_vocab(*const c_void) -> *const c_void;
        llama_context_default_params() -> ContextParams;
        llama_init_from_model(*mut c_void, ContextParams) -> *mut c_void;
        llama_free(*mut c_void);
        llama_decode(*mut c_void, Batch) -> i32;
        llama_get_logits_ith(*mut c_void, i32) -> *const f32;
        llama_get_memory(*const c_void) -> *mut c_void;
        llama_memory_clear(*mut c_void, bool);
        llama_memory_seq_rm(*mut c_void, i32, i32, i32) -> bool;
        llama_vocab_n_tokens(*const c_void) -> i32;
        llama_vocab_is_eog(*const c_void, i32) -> bool;
        llama_vocab_bos(*const c_void) -> i32;
        llama_tokenize(*const c_void, *const c_char, i32, *mut i32, i32, bool, bool) -> i32;
        llama_token_to_piece(*const c_void, i32, *mut c_char, i32, i32, bool) -> i32;
    }
}

/// The loaded libraries.
pub struct Llama {
    call: Functions,
    /// Kept so that the functions stay valid.
    _libraries: [Library; 3],
}

/// The latest thing that went wrong, in llama.cpp's words.
static COMPLAINT: Mutex<String> = Mutex::new(String::new());

unsafe extern "C" fn log(level: i32, text: *const c_char, _: *mut c_void) {
    const ERROR: i32 = 4;
    if level == ERROR && !text.is_null() {
        // SAFETY: llama.cpp passes a text that ends with a zero.
        let text = unsafe { CStr::from_ptr(text) }.to_string_lossy();
        let mut complaint = COMPLAINT.lock().unwrap_or_else(PoisonError::into_inner);
        if complaint.is_empty() {
            *complaint = text.trim().to_string();
        }
    }
}

fn complaint() -> String {
    let mut complaint = COMPLAINT.lock().unwrap_or_else(PoisonError::into_inner);
    match std::mem::take(&mut *complaint) {
        empty if empty.is_empty() => "llama.cpp gave no reason".into(),
        reason => reason,
    }
}

fn open(folder: &Path, name: &str) -> Result<Library> {
    let file = folder.join(libloading::library_filename(name));
    let load = || {
        #[cfg(windows)]
        {
            // Finds the libraries that this one needs in its own folder.
            const OWN_FOLDER: u32 = 8;
            // SAFETY: these are the official libraries, whose start-up code is safe to run.
            unsafe { libloading::os::windows::Library::load_with_flags(&file, OWN_FOLDER) }
                .map(Library::from)
        }
        #[cfg(not(windows))]
        // SAFETY: as above.
        unsafe {
            Library::new(&file)
        }
    };
    load().with_context(|| format!("could not load {}", file.display()))
}

impl Llama {
    /// Loads release [`RELEASE`] from a folder.
    pub fn load(folder: &Path) -> Result<Self> {
        let folder = std::path::absolute(folder)?;
        let base = open(&folder, "ggml-base")?;
        let backends = open(&folder, "ggml")?;
        let llama = open(&folder, "llama")?;
        // SAFETY: the caller's folder holds the release whose layouts are declared here, and the
        // libraries are kept beside the functions.
        let call = unsafe { Functions::load(&base, &backends, &llama) }?;
        let path = c_text(&folder.to_string_lossy())?;
        // SAFETY: plain start-up calls, with a valid text.
        unsafe {
            (call.llama_log_set)(log, null_mut());
            (call.ggml_backend_load_all_from_path)(path.as_ptr());
            (call.llama_backend_init)();
        }
        Ok(Self {
            call,
            _libraries: [base, backends, llama],
        })
    }
}

// SAFETY: the functions used through a shared reference only read tables that never change after
// `load`, or make objects of their own.
unsafe impl Sync for Llama {}
// SAFETY: as above.
unsafe impl Send for Llama {}

/// Stored numbers.
impl Llama {
    fn kind(&self, kind: i32) -> Result<&Kind> {
        ensure!(
            (0..KINDS).contains(&kind),
            "an unknown way to store numbers"
        );
        // SAFETY: the kind is in the table, which lasts as long as the library.
        let found = unsafe { (self.call.ggml_get_type_traits)(kind).as_ref() };
        found
            .filter(|k| k.block > 0 && k.size > 0)
            .context("an unknown way to store numbers")
    }

    /// The bytes that this many numbers take.
    pub fn row_size(&self, kind: i32, count: u64) -> Result<u64> {
        let kind = self.kind(kind)?;
        let block = u64::try_from(kind.block)?;
        ensure!(count.is_multiple_of(block), "a damaged file");
        Ok(count / block * kind.size as u64)
    }

    /// Unpacks stored numbers.
    pub fn numbers(&self, kind: i32, bytes: &[u8], count: usize) -> Result<Vec<f32>> {
        ensure!(
            self.row_size(kind, count as u64)? == bytes.len() as u64,
            "a damaged file"
        );
        if kind == FLOAT {
            let (words, _) = bytes.as_chunks::<4>();
            return Ok(words.iter().map(|&w| f32::from_le_bytes(w)).collect());
        }
        let unpack = self.kind(kind)?.to_numbers;
        let unpack = unpack.context("a way to store numbers that cannot be unpacked")?;
        // The library reads these as larger units, which have to be in line.
        let mut lined = vec![0u64; bytes.len().div_ceil(8)];
        let mut numbers = vec![0f32; count];
        // SAFETY: both lists are as long as the library expects, checked above, and in line.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                lined.as_mut_ptr().cast::<u8>(),
                bytes.len(),
            );
            unpack(
                lined.as_ptr().cast(),
                numbers.as_mut_ptr(),
                i64::try_from(count)?,
            );
        }
        Ok(numbers)
    }
}

fn c_text(text: &str) -> Result<CString> {
    CString::new(text).context("a zero in the text")
}

/// A result inside the model, before it is overwritten. Only valid during the callback.
pub struct Tensor<'a> {
    raw: &'a RawTensor,
    call: &'a Functions,
}

impl Tensor<'_> {
    /// The sizes, fastest first.
    pub fn size(&self) -> [usize; 4] {
        self.raw.size.map(|n| usize::try_from(n).unwrap_or(0))
    }

    /// Hands over each row, with its place in the second and third directions.
    pub fn rows<T: Number>(
        &self,
        buffer: &mut Vec<u8>,
        mut take: impl FnMut(usize, usize, &mut dyn Iterator<Item = T>),
    ) -> bool {
        if self.raw.kind != T::KIND || self.raw.stride[0] != 4 {
            return false;
        }
        // SAFETY: the tensor is valid during the callback.
        let bytes = unsafe { (self.call.ggml_nbytes)(self.raw) };
        buffer.resize(bytes, 0);
        // SAFETY: the buffer has room for the whole tensor.
        unsafe {
            (self.call.ggml_backend_tensor_get)(self.raw, buffer.as_mut_ptr().cast(), 0, bytes);
        }
        let [across, down, deep, _] = self.size();
        for z in 0..deep {
            for y in 0..down {
                let start = z * self.raw.stride[2] + y * self.raw.stride[1];
                let Some(row) = buffer.get(start..start + across * 4) else {
                    return false;
                };
                let (words, _) = row.as_chunks::<4>();
                take(y, z, &mut words.iter().map(|&w| T::from_bytes(w)));
            }
        }
        true
    }
}

pub trait Number: Copy {
    const KIND: i32;
    fn from_bytes(bytes: [u8; 4]) -> Self;
}

impl Number for f32 {
    const KIND: i32 = FLOAT;
    fn from_bytes(bytes: [u8; 4]) -> Self {
        Self::from_le_bytes(bytes)
    }
}

impl Number for i32 {
    const KIND: i32 = INTEGER;
    fn from_bytes(bytes: [u8; 4]) -> Self {
        Self::from_le_bytes(bytes)
    }
}

/// Sees results inside the model as they are computed.
pub trait Observer {
    /// Whether to look at this result. `layer` counts from 0.
    fn wants(&mut self, name: &str, layer: usize, tensor: &Tensor) -> bool;
    fn see(&mut self, name: &str, layer: usize, tensor: &Tensor);
}

struct Watching<O> {
    observer: O,
    call: *const Functions,
}

unsafe extern "C" fn watch<O: Observer>(
    tensor: *const RawTensor,
    asking: bool,
    data: *mut c_void,
) -> bool {
    // SAFETY: `data` is the `Watching` that `Model::load` made for this context, and nothing else
    // uses it while the model computes. The tensor is valid during the call.
    let (watching, raw) = unsafe { (&mut *data.cast::<Watching<O>>(), &*tensor) };
    // SAFETY: llama.cpp ends names with a zero.
    let name = unsafe { CStr::from_ptr(raw.name.as_ptr()) };
    let Some((name, layer)) = name.to_str().ok().and_then(|n| n.rsplit_once('-')) else {
        return !asking;
    };
    let Ok(layer) = layer.parse() else {
        return !asking;
    };
    let tensor = Tensor {
        raw,
        // SAFETY: the functions outlive the model.
        call: unsafe { &*watching.call },
    };
    if asking {
        return watching.observer.wants(name, layer, &tensor);
    }
    watching.observer.see(name, layer, &tensor);
    true
}

/// A model with a memory for one conversation, computed on the processor.
pub struct Model<O> {
    llama: std::sync::Arc<Llama>,
    model: *mut c_void,
    context: *mut c_void,
    vocabulary: *const c_void,
    watching: *mut Watching<O>,
    pub layers: usize,
    pub words: usize,
}

// SAFETY: llama.cpp allows use from any thread, one at a time, which `&mut self` ensures.
unsafe impl<O: Send> Send for Model<O> {}

impl<O: Observer> Model<O> {
    pub fn load(
        llama: &std::sync::Arc<Llama>,
        file: &Path,
        context_size: usize,
        batch: usize,
        threads: usize,
        observer: O,
    ) -> Result<Self> {
        let call = &llama.call;
        let path = c_text(&file.to_string_lossy())?;
        drop(complaint());
        // SAFETY: the parameters come from llama.cpp itself, with a few plain values changed.
        let model = unsafe {
            let mut params = (call.llama_model_default_params)();
            params.gpu_layers = 0; // the graphics card is Ollama's
            // Without a second, rearranged copy of the weights in memory. Ollama has one as well, and
            // what is read straight from the file can be let go when memory runs short.
            params.flags[USE_EXTRA_BUFFERS] = false;
            (call.llama_model_load_from_file)(path.as_ptr(), params)
        };
        ensure!(!model.is_null(), "{}", complaint());
        // From here on, dropping this frees everything.
        let mut this = Self {
            llama: llama.clone(),
            model,
            context: null_mut(),
            vocabulary: null(),
            watching: Box::into_raw(Box::new(Watching {
                observer,
                call: &raw const llama.call,
            })),
            layers: 0,
            words: 0,
        };
        // SAFETY: the model is valid, and `watching` stays in place until the context is freed.
        unsafe {
            this.vocabulary = (call.llama_model_get_vocab)(model);
            this.layers = usize::try_from((call.llama_model_n_layer)(model))?;
            this.words = usize::try_from((call.llama_vocab_n_tokens)(this.vocabulary))?;
            let mut params = (call.llama_context_default_params)();
            params.context = u32::try_from(context_size)?;
            params.batch = u32::try_from(batch)?;
            params.micro_batch = params.batch;
            params.threads = i32::try_from(threads)?;
            params.threads_batch = params.threads;
            params.flash_attention = 0; // it never writes the attention down
            params.offload_attention = false;
            params.watch = Some(watch::<O>);
            params.watch_data = this.watching.cast();
            this.context = (call.llama_init_from_model)(model, params);
        }
        ensure!(!this.context.is_null(), "{}", complaint());
        Ok(this)
    }

    pub fn observer(&mut self) -> &mut O {
        // SAFETY: the model is not computing, because that borrows `self`.
        unsafe { &mut (*self.watching).observer }
    }

    /// Reads tokens that follow the first `position` ones. With `all`, there are predictions after
    /// each token, not just the last.
    pub fn read(&mut self, tokens: &[i32], position: usize, all: bool) -> Result<()> {
        let positions: Vec<i32> = (position..position + tokens.len())
            .map(i32::try_from)
            .collect::<Result<_, _>>()?;
        let counts = vec![1; tokens.len()];
        let sequence = [0];
        let sequences = vec![sequence.as_ptr(); tokens.len()];
        let mut outputs = vec![i8::from(all); tokens.len()];
        if let Some(last) = outputs.last_mut() {
            *last = 1;
        }
        let batch = Batch {
            count: i32::try_from(tokens.len())?,
            token: tokens.as_ptr(),
            embedding: null(),
            position: positions.as_ptr(),
            sequence_count: counts.as_ptr(),
            sequences: sequences.as_ptr(),
            outputs: outputs.as_ptr(),
        };
        // SAFETY: every list has `count` entries and outlives the call.
        let result = unsafe { (self.llama.call.llama_decode)(self.context, batch) };
        if result != 0 {
            bail!("the replay failed: {}", complaint());
        }
        Ok(())
    }

    /// The scores of every possible next token, after a token of the latest batch.
    pub fn scores(&self, index: usize) -> Option<&[f32]> {
        // SAFETY: llama.cpp returns null for an index without predictions, and otherwise a score
        // for each token, valid until the next `read`.
        unsafe {
            let index = i32::try_from(index).ok()?;
            let scores = (self.llama.call.llama_get_logits_ith)(self.context, index);
            (!scores.is_null()).then(|| std::slice::from_raw_parts(scores, self.words))
        }
    }

    /// Forgets everything from `position` on. Some models can only forget everything, and then
    /// this returns `false`.
    pub fn forget_from(&mut self, position: usize) -> bool {
        // SAFETY: the context is valid.
        unsafe {
            let memory = (self.llama.call.llama_get_memory)(self.context);
            let from = i32::try_from(position).unwrap_or(i32::MAX);
            if position > 0 && (self.llama.call.llama_memory_seq_rm)(memory, 0, from, -1) {
                return true;
            }
            (self.llama.call.llama_memory_clear)(memory, true);
        }
        position == 0
    }

    /// Splits text into tokens. Marks such as `<|im_start|>` count as one.
    pub fn tokens(&self, text: &str, start: bool) -> Result<Vec<i32>> {
        let size = i32::try_from(text.len())?;
        let mut tokens = vec![0; text.len() + 8];
        // SAFETY: both lists have the sizes given.
        let count = unsafe {
            (self.llama.call.llama_tokenize)(
                self.vocabulary,
                text.as_ptr().cast(),
                size,
                tokens.as_mut_ptr(),
                i32::try_from(tokens.len())?,
                start,
                true,
            )
        };
        tokens.truncate(usize::try_from(count).context("could not split the text into tokens")?);
        Ok(tokens)
    }

    /// The bytes of a token. They need not be whole characters.
    pub fn piece(&self, token: i32) -> Vec<u8> {
        let mut bytes = vec![0u8; 64];
        for _ in 0..2 {
            let size = bytes.len() as i32;
            // SAFETY: the list has the size given.
            let count = unsafe {
                (self.llama.call.llama_token_to_piece)(
                    self.vocabulary,
                    token,
                    bytes.as_mut_ptr().cast(),
                    size,
                    0,
                    true,
                )
            };
            // A negative count is the size it needs.
            bytes.resize(count.unsigned_abs() as usize, 0);
            if count >= 0 {
                break;
            }
        }
        bytes
    }

    pub fn ends_reply(&self, token: i32) -> bool {
        // SAFETY: the vocabulary is valid.
        unsafe { (self.llama.call.llama_vocab_is_eog)(self.vocabulary, token) }
    }

    /// The mark that starts every text, if the model has one.
    pub fn start(&self) -> i32 {
        // SAFETY: the vocabulary is valid.
        unsafe { (self.llama.call.llama_vocab_bos)(self.vocabulary) }
    }
}

impl<O> Drop for Model<O> {
    fn drop(&mut self) {
        // SAFETY: made by the matching functions, and freed once. The context goes first, because
        // it uses the others.
        unsafe {
            if !self.context.is_null() {
                (self.llama.call.llama_free)(self.context);
            }
            (self.llama.call.llama_model_free)(self.model);
            drop(Box::from_raw(self.watching));
        }
    }
}
