use super::Error;
use std::{
    fs::File,
    io::{self, BufRead},
};

pub fn read(
    path: Option<&str>,
    columns: Option<&str>,
    drop_missing: bool,
) -> Result<Vec<Vec<String>>, Error> {
    let Some(path) = path else {
        if columns.is_some() {
            return Err("--columns requires --input".into());
        }
        let mut data = vec![];
        for line in io::stdin().lock().lines() {
            let l = line?;
            let r: Vec<_> = l
                .split('#')
                .next()
                .unwrap()
                .split_whitespace()
                .map(String::from)
                .collect();
            if !r.is_empty() {
                data.push(r);
            }
        }
        return Ok(data);
    };
    let fields: Vec<_> = columns
        .ok_or("specify --columns in model order")?
        .split(',')
        .collect();
    let mut data = vec![];
    let mut skipped = 0;
    let mut add = |row: Vec<String>| -> Result<(), Error> {
        if row.iter().any(|x| {
            matches!(
                x.to_ascii_lowercase().as_str(),
                "" | "na" | "n/a" | "null" | "nan" | "?" | "."
            )
        }) {
            if !drop_missing {
                return Err(format!(
                    "missing value in {path} record {}, use --drop-missing to omit",
                    data.len() + 1
                )
                .into());
            }
            skipped += 1;
        } else {
            data.push(row);
        }
        Ok(())
    };
    if path.ends_with(".json") {
        use serde_json::Value;
        let rows: Vec<serde_json::Map<String, Value>> = serde_json::from_reader(File::open(path)?)?;
        for row in rows {
            let values = fields
                .iter()
                .map(|key| -> Result<String, Error> {
                    Ok(
                        match row
                            .get(*key)
                            .ok_or_else(|| format!("absent JSON field {key}"))?
                        {
                            Value::Null => String::new(),
                            Value::Bool(x) => u8::from(*x).to_string(),
                            Value::String(x) => x.trim().to_owned(),
                            Value::Number(x) => x.to_string(),
                            _ => return Err("expected scalar field".into()),
                        },
                    )
                })
                .collect::<Result<_, _>>()?;
            add(values)?;
        }
    } else {
        let mut reader = csv::ReaderBuilder::new()
            .trim(csv::Trim::All)
            .from_path(path)?;
        let headers = reader.headers()?;
        let indices = fields
            .iter()
            .map(|field| {
                let mut it = headers.iter().enumerate().filter(|(_, h)| h == field);
                match (it.next(), it.next()) {
                    (Some((i, _)), None) => Ok(i),
                    _ => Err(format!("absent or ambiguous CSV field {field}")),
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        for record in reader.records() {
            let r = record?;
            add(indices.iter().map(|&i| r[i].to_owned()).collect())?;
        }
    }
    eprintln!("{path} retained {} omitted {skipped}", data.len());
    if data.is_empty() {
        return Err("no complete records".into());
    }
    Ok(data)
}

pub fn counts(data: Vec<Vec<String>>, bayes: bool) -> Result<Vec<Vec<String>>, Error> {
    let mut out = Vec::with_capacity(2 * data.len());
    let mut corrected = 0;
    let mut excluded = 0;
    let mut studies = std::collections::BTreeSet::new();
    for (i, r) in data.into_iter().enumerate() {
        if r.len() != 5 || !studies.insert(r[0].clone()) {
            return Err(
                "expected unique study, treated events, total, control events, total".into(),
            );
        }
        let mut arms = [(0, 0); 2];
        for (v, j) in arms.iter_mut().zip([3, 1]) {
            *v = (r[j].parse::<u32>()?, r[j + 1].parse::<u32>()?);
            if v.1 == 0 || v.0 > v.1 {
                return Err("invalid counts".into());
            }
        }
        if !bayes && (arms.iter().all(|&(y, _)| y == 0) || arms.iter().all(|&(y, n)| y == n)) {
            excluded += 1;
            continue;
        }
        let cc = if !bayes && arms.iter().any(|&(y, n)| y == 0 || y == n) {
            corrected += 1;
            0.5
        } else {
            0.
        };
        for (j, (y, n)) in arms.into_iter().enumerate() {
            let mut row = vec![i.to_string(), j.to_string()];
            if bayes {
                row.extend([y.to_string(), n.to_string(), "0".into(), "1".into()]);
            } else {
                let (a, b) = (y as f64 + cc, (n - y) as f64 + cc);
                row.extend([
                    (a / b).ln().to_string(),
                    (a.recip() + b.recip()).to_string(),
                ]);
            }
            out.push(row);
        }
    }
    eprintln!("corrected {corrected} excluded {excluded}");
    Ok(out)
}
