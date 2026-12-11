// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
use std::ffi::c_void;
use std::ptr;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use dag_ml_core::DagMlError;
use nirs4all::pipeline_workflow::run_staged_selection_pipeline;
use serde_json::json;
use sha2::{Digest, Sha256};

#[repr(C)]
struct Bytes {
    ptr: *const u8,
    len: usize,
}

#[link(name = "n4m_staged_anchor")]
extern "C" {
    fn n4m_staged_anchor_create() -> *mut c_void;
    fn n4m_staged_anchor_destroy(controller: *mut c_void);
    fn n4m_staged_anchor_invoke(controller: *mut c_void, input: Bytes, output: *mut Bytes) -> i32;
}

struct NativeController(*mut c_void);
impl Drop for NativeController {
    fn drop(&mut self) {
        unsafe { n4m_staged_anchor_destroy(self.0) };
    }
}

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .context("expected a recipe path")?;
    let recipe = std::fs::read_to_string(path)?;
    let handle = NativeController(unsafe { n4m_staged_anchor_create() });
    if handle.0.is_null() {
        bail!("failed to construct the native Methods controller");
    }
    let started = Instant::now();
    let outcome = run_staged_selection_pipeline(&recipe, |task| {
        let task = serde_json::to_vec(&task)?;
        let mut reply = Bytes {
            ptr: ptr::null(),
            len: 0,
        };
        let status = unsafe {
            n4m_staged_anchor_invoke(
                handle.0,
                Bytes {
                    ptr: task.as_ptr(),
                    len: task.len(),
                },
                &mut reply,
            )
        };
        if status != 0 || reply.ptr.is_null() {
            return Err(DagMlError::RuntimeValidation(
                "The C++ Methods controller refused the task".into(),
            ));
        }
        let bytes = unsafe { std::slice::from_raw_parts(reply.ptr, reply.len) };
        serde_json::from_slice(bytes).map_err(Into::into)
    })?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.;
    let payload = json!({
        "recipe_sha256": format!("{:x}", Sha256::digest(recipe)),
        "entry_point": "nirs4all::pipeline_workflow::run_staged_selection_pipeline",
        "elapsed_ms": elapsed_ms,
        "outcome": outcome
    });
    println!("{}", serde_json::to_string(&payload)?);
    Ok(())
}
