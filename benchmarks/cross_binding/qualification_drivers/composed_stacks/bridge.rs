// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
use dag_ml_core::{DagMlError, Result};
use serde_json::{json, Value};
use std::ffi::{c_int, c_void};
use std::sync::Arc;
mod stack;

#[repr(C)]
pub struct Matrix {
    data: *const f64,
    rows: usize,
    columns: usize,
}

#[repr(C)]
pub struct Reply {
    bytes: *const u8,
    length: usize,
}

type Callback = unsafe extern "C" fn(
    user: *mut c_void,
    operation: c_int,
    recipe: *const u8,
    recipe_len: usize,
    x: Matrix,
    y: Matrix,
    q: Matrix,
    output: *mut f64,
    output_len: usize,
) -> c_int;

fn matrix(rows: Vec<Vec<f64>>) -> (Vec<f64>, usize, usize) {
    let n = rows.len();
    let p = rows.first().map_or(0, Vec::len);
    (rows.into_iter().flatten().collect(), n, p)
}

fn view((data, rows, columns): &(Vec<f64>, usize, usize)) -> Matrix {
    Matrix {
        data: data.as_ptr(),
        rows: *rows,
        columns: *columns,
    }
}

fn communicate(input: &Value, callback: Callback, user: usize) -> Result<Value> {
    let training = matrix(serde_json::from_value(input["x"].clone())?);
    let is_grid = input["operation"] == "ridge_grid";
    let response = if is_grid {
        matrix(Vec::new())
    } else {
        matrix(serde_json::from_value(input["y"].clone())?)
    };
    let query = if is_grid {
        matrix(Vec::new())
    } else {
        matrix(serde_json::from_value(input["query"].clone())?)
    };
    let recipe = serde_json::to_vec(&input["steps"])?;
    let len = if is_grid { 50 } else { query.1 * response.2 };
    let mut output = vec![0.0; len];
    let status = unsafe {
        callback(
            user as *mut c_void,
            i32::from(is_grid),
            recipe.as_ptr(),
            recipe.len(),
            view(&training),
            view(&response),
            view(&query),
            output.as_mut_ptr(),
            len,
        )
    };
    if status != 0 || output.iter().any(|value| !value.is_finite()) {
        return Err(DagMlError::RuntimeValidation(
            "The host Methods fit or Ridge grid refused the task".into(),
        ));
    }
    if is_grid {
        Ok(json!({"alphas": output}))
    } else {
        Ok(json!({"prediction": output.chunks_exact(response.2).collect::<Vec<_>>()}))
    }
}

#[no_mangle]
pub unsafe extern "C" fn n4a_stack_run(
    input: *const u8,
    input_len: usize,
    callback: Callback,
    user: *mut c_void,
    sdk: c_int,
) -> Reply {
    let main_thread = std::thread::current().id();
    let user = user as usize;
    let result = std::panic::catch_unwind(|| -> Result<Value> {
        let bytes = unsafe { std::slice::from_raw_parts(input, input_len) };
        let request = serde_json::from_slice(bytes)?;
        stack::execute(
            &request,
            Arc::new(move |fit| {
                if std::thread::current().id() != main_thread {
                    return Err(DagMlError::RuntimeValidation(
                        "A foreign-language controller must run on its host thread".into(),
                    ));
                }
                communicate(fit, callback, user)
            }),
            sdk != 0,
        )
    });
    let text = match result {
        Ok(Ok(value)) => value,
        Ok(Err(error)) => json!({"error": error.to_string()}),
        Err(_) => json!({"error": "Native stack controller panicked"}),
    };
    let bytes = serde_json::to_vec(&text)
        .expect("Serializable response")
        .into_boxed_slice();
    let length = bytes.len();
    Reply {
        bytes: Box::into_raw(bytes) as *const u8,
        length,
    }
}

#[no_mangle]
pub unsafe extern "C" fn n4a_stack_reply_free(reply: Reply) {
    let slice = std::ptr::slice_from_raw_parts_mut(reply.bytes as *mut u8, reply.length);
    drop(unsafe { Box::from_raw(slice) });
}
