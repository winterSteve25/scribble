use anyhow::{Context, Result};
use whisper_rs::{WhisperContext, WhisperContextParameters};

use super::logging::init_whisper_logging;

/// Load a Whisper model and return an initialized `WhisperContext`.
pub fn get_context(model_path: &str) -> Result<WhisperContext> {
    init_whisper_logging();

    #[cfg_attr(not(all(windows, feature = "vulkan")), allow(unused_mut))]
    let mut ctx_params = WhisperContextParameters::default();

    // With the Vulkan backend on Windows, whisper defaults `use_gpu = true` and will
    // call into vulkan-1.dll. Consumers typically delay-load that DLL so the app can
    // launch without a Vulkan loader, but then whisper would fault the moment it
    // touches Vulkan. Probe for the loader first and fall back to CPU when it's
    // missing, so transcription degrades gracefully instead of crashing.
    #[cfg(all(windows, feature = "vulkan"))]
    if !vulkan_loader_available() {
        ctx_params.use_gpu = false;
    }

    let ctx = WhisperContext::new_with_params(model_path, ctx_params)
        .with_context(|| format!("failed to load model from path: {model_path}"))?;

    Ok(ctx)
}

/// Returns true if the Vulkan loader (vulkan-1.dll) can be loaded, used to avoid
/// triggering a delay-loaded vulkan-1 import on machines without a Vulkan-capable
/// driver.
#[cfg(all(windows, feature = "vulkan"))]
fn vulkan_loader_available() -> bool {
    use std::os::windows::ffi::OsStrExt;

    // kernel32 is always linked on Windows; a minimal LoadLibrary/FreeLibrary probe
    // avoids pulling in a Win32 bindings crate for a single call.
    unsafe extern "system" {
        fn LoadLibraryW(name: *const u16) -> *mut core::ffi::c_void;
        fn FreeLibrary(module: *mut core::ffi::c_void) -> i32;
    }

    let name: Vec<u16> = std::ffi::OsStr::new("vulkan-1.dll")
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();

    // SAFETY: `name` is a valid NUL-terminated UTF-16 string for the duration of the
    // call; the returned handle is only passed back to FreeLibrary, never dereferenced.
    unsafe {
        let handle = LoadLibraryW(name.as_ptr());
        if handle.is_null() {
            false
        } else {
            FreeLibrary(handle);
            true
        }
    }
}
