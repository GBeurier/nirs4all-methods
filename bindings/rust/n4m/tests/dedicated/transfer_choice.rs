//! `parity/transfer_choice_reference.py` computes the stored rankings with NumPy, SciPy and
//! PyWavelets, from the score written in `n4m/domain_adaptation.h`.
use n4m::roles::{run_procedure, Estimator, FitInputs, ParamValue, Params};
use n4m::transfer::{default_candidates, transfer_choice, TransferChoiceOptions, MEASURE_NAMES};
use n4m::{Context, Matrix};
use serde_json::Value;

const METHOD: &str = "utilities.transfer_choice";

fn matrix(rows: &Value) -> Matrix {
    let rows: Vec<Vec<f64>> = serde_json::from_value(rows.clone()).unwrap();
    Matrix {
        rows: rows.len(),
        cols: rows[0].len(),
        data: rows.concat(),
    }
}

fn step(ctx: &Context, text: &str) -> Estimator {
    let step: Value = serde_json::from_str(text).unwrap();
    let id = step["method_id"].as_str().unwrap();
    let mut params = Params::new(ctx, id).unwrap();
    for (name, value) in step["params"].as_object().unwrap() {
        let value = match (name.as_str(), value) {
            ("sigma", value) => ParamValue::Double(value.as_f64().unwrap()),
            (_, Value::String(choice)) => ParamValue::Enum(choice.clone()),
            (_, value) => ParamValue::Int(value.as_i64().unwrap()),
        };
        params.set(name, &value).unwrap();
    }
    Estimator::new(ctx, id, Some(&params)).unwrap()
}

#[test]
fn the_session_and_the_procedure_give_the_stored_rankings() {
    let ctx = Context::new().unwrap();
    let document: Value = serde_json::from_str(include_str!(
        "../../../../../parity/fixtures/transfer_choice_v1.json"
    ))
    .unwrap();
    let texts = default_candidates(&ctx).unwrap();
    assert_eq!(texts.len(), 18);
    let candidates: Vec<Vec<usize>> = (0..texts.len()).map(|at| vec![at]).collect();
    for (name, case) in document["cases"].as_object().unwrap() {
        let (source, target) = (matrix(&case["source"]), matrix(&case["target"]));
        let mut options = TransferChoiceOptions::new().unwrap();
        let mut params = Params::new(&ctx, METHOD).unwrap();
        for (key, value) in case["params"].as_object().unwrap() {
            let number = value.as_f64().unwrap();
            let mut given = ParamValue::Double(number);
            if value.is_i64() {
                given = ParamValue::Int(number as i64);
            }
            match key.as_str() {
                "n_components" => options.n_components = number as i64,
                "depth" => options.depth = number as i64,
                "keep" => options.keep = number as i64,
                "centroid_weight" => options.centroid_weight = number,
                "covariance_weight" => options.covariance_weight = number,
                "spread_weight" => options.spread_weight = number,
                "evr_weight" => options.evr_weight = number,
                other => panic!("{other}"),
            }
            params.set(key, &given).unwrap();
        }
        let ranking = transfer_choice(
            &ctx,
            source.as_ref(),
            target.as_ref(),
            &candidates,
            &options,
            |chain| {
                let (mut a, mut b) = (source.clone(), target.clone());
                for at in chain {
                    let mut model = step(&ctx, &texts[*at]);
                    model.fit(&ctx, &FitInputs::new(a.as_ref()))?;
                    (a, b) = (
                        model.transform(&ctx, a.as_ref())?,
                        model.transform(&ctx, b.as_ref())?,
                    );
                }
                Ok::<_, n4m::Error>((a, b))
            },
        )
        .unwrap();
        let expected: Vec<f64> = serde_json::from_value(case["scores"].clone()).unwrap();
        assert_eq!(ranking.chains.len(), expected.len(), "{name}");
        for (own, expected) in ranking.chains.iter().zip(&expected) {
            assert!((own.score - expected).abs() <= 1e-9, "{name}");
        }
        let offsets: Vec<usize> = serde_json::from_value(case["chain_offsets"].clone()).unwrap();
        let steps: Vec<usize> = serde_json::from_value(case["chain_steps"].clone()).unwrap();
        assert_eq!(ranking.chains[0].steps, steps[..offsets[1]], "{name}");
        let left_out: Vec<usize> = serde_json::from_value(case["left_out"].clone()).unwrap();
        let own: Vec<usize> = ranking.left_out.iter().map(|(chain, _)| chain[0]).collect();
        assert_eq!(own, left_out, "{name}");

        // The procedure is the same search, bit for bit.
        let inputs = FitInputs::new(source.as_ref()).x_target(target.as_ref());
        let result = run_procedure(&ctx, METHOD, Some(&params), &inputs).unwrap();
        let scores: Vec<f64> = ranking.chains.iter().map(|chain| chain.score).collect();
        assert_eq!(result.double_matrix("scores").unwrap().data, scores);
        let chain_steps: Vec<i64> = ranking
            .chains
            .iter()
            .flat_map(|chain| chain.steps.iter().map(|step| *step as i64))
            .collect();
        assert_eq!(result.int64_vector("chain_steps").unwrap(), chain_steps);
        assert_eq!(
            result.string_vector("measure_names").unwrap(),
            MEASURE_NAMES
        );
    }
}

#[test]
fn a_step_of_the_caller_that_fails_is_left_out() {
    let ctx = Context::new().unwrap();
    let x = Matrix {
        rows: 4,
        cols: 2,
        data: vec![0., 1., 2., 5., 4., 3., 1., 7.],
    };
    let options = TransferChoiceOptions::new().unwrap();
    let ranking = transfer_choice(
        &ctx,
        x.as_ref(),
        x.as_ref(),
        &[vec![7], vec![3]],
        &options,
        |chain| match chain {
            [7] => Err("no such step"),
            _ => Ok((x.clone(), x.clone())),
        },
    )
    .unwrap();
    assert_eq!(ranking.left_out, [(vec![7], "no such step".to_owned())]);
    let steps: Vec<_> = ranking
        .chains
        .iter()
        .map(|chain| &chain.steps[..])
        .collect();
    assert_eq!(steps, [&[3][..], &[]]);
    let one = Matrix {
        rows: 1,
        cols: 2,
        data: vec![0., 1.],
    };
    let refused = transfer_choice(&ctx, x.as_ref(), one.as_ref(), &[], &options, |_| {
        Err::<(Matrix, Matrix), _>("unused")
    });
    assert!(refused.unwrap_err().message.contains("two rows of each"));
}
