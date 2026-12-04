// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//! Native role fits for the DAG stack conformance transport.

use n4m::roles::{method_info, FitInputs, ParamType, Params, RolePipeline};
use n4m::{Context, MatrixRef};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};

fn parameters(
    context: &Context,
    method: &str,
    values: &Value,
) -> Result<Params, Box<dyn std::error::Error>> {
    let manifest = method_info(method)?;
    let mut params = Params::new(context, method)?;
    for (name, value) in values
        .as_object()
        .ok_or_else(|| io::Error::other("expected parameter object"))?
    {
        let declared = manifest
            .params
            .iter()
            .find(|parameter| parameter.name == *name)
            .ok_or_else(|| io::Error::other(format!("unknown parameter {name}")))?;
        let invalid = || io::Error::other(format!("invalid value for {name}"));
        match declared.param_type {
            ParamType::Int => params.set_int(name, value.as_i64().ok_or_else(invalid)?)?,
            ParamType::Double => params.set_double(name, value.as_f64().ok_or_else(invalid)?)?,
            ParamType::Bool => params.set_bool(name, value.as_bool().ok_or_else(invalid)?)?,
            ParamType::Enum => params.set_enum(name, value.as_str().ok_or_else(invalid)?)?,
            ParamType::IntArray => {
                params.set_int_array(name, &serde_json::from_value::<Vec<i64>>(value.clone())?)?
            }
            ParamType::DoubleArray => params
                .set_double_array(name, &serde_json::from_value::<Vec<f64>>(value.clone())?)?,
        };
    }
    Ok(params)
}

struct Buffer {
    data: Vec<f64>,
    n: usize,
    p: usize,
}
impl Buffer {
    fn read(value: &Value) -> Result<Self, Box<dyn std::error::Error>> {
        let rows: Vec<Vec<f64>> = serde_json::from_value(value.clone())?;
        let n = rows.len();
        let p = rows.first().map_or(0, Vec::len);
        if p == 0 || !rows.iter().all(|row| row.len() == p) {
            return Err(io::Error::other("expected a rectangular nonempty feature matrix").into());
        }
        Ok(Self {
            data: rows.into_iter().flatten().collect(),
            n,
            p,
        })
    }
    fn view(&self) -> Result<MatrixRef<'_>, n4m::Error> {
        MatrixRef::row_major(&self.data, self.n, self.p)
    }
}

fn fit(context: &Context, request: &Value) -> Result<Value, Box<dyn std::error::Error>> {
    let recipes = request["steps"]
        .as_array()
        .ok_or_else(|| io::Error::other("expected the role recipe"))?;
    let configured = recipes
        .iter()
        .map(|recipe| {
            let method = recipe["method_id"]
                .as_str()
                .ok_or_else(|| io::Error::other("method ID is required"))?;
            Ok::<_, Box<dyn std::error::Error>>((
                method,
                parameters(context, method, &recipe["params"])?,
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let steps = configured
        .iter()
        .map(|(method, params)| (*method, Some(params)))
        .collect::<Vec<_>>();
    let mut pipeline = RolePipeline::new(context, &steps)?;
    let train = Buffer::read(&request["x"])?;
    let target = &request["y"];
    let target = if target.get(0).is_some_and(Value::is_array) {
        Buffer::read(target)?
    } else {
        let values: Vec<f64> = serde_json::from_value(target.clone())?;
        Buffer {
            n: values.len(),
            p: 1,
            data: values,
        }
    };
    pipeline.fit(context, &FitInputs::new(train.view()?).y(target.view()?))?;
    let query = Buffer::read(&request["query"])?;
    let prediction = pipeline.predict(context, query.view()?, None)?;
    Ok(json!({"prediction": prediction.data.chunks_exact(prediction.cols).collect::<Vec<_>>()}))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let context = Context::new()?;
    let mut stdout = io::stdout().lock();
    for request in io::stdin().lock().lines() {
        let result = serde_json::from_str(&request?)
            .map_err(Into::into)
            .and_then(|request| fit(&context, &request));
        let response = result.unwrap_or_else(|error| json!({"error": error.to_string()}));
        writeln!(stdout, "{response}")?;
        stdout.flush()?;
    }
    Ok(())
}
