//! How a computation tells its caller what it did and what looked wrong, without knowing
//! whether that caller is Python, C or a test.

/// Receives the messages of a computation while it runs.
pub trait Report {
    /// Progress and results, what the Python functions used to `print`.
    fn info(&mut self, message: &str);
    /// Something the caller should look at, although the computation went on.
    fn warn(&mut self, message: &str);
}

/// Writes messages to stdout and warnings to stderr.
#[derive(Debug, Default, Clone, Copy)]
pub struct Console;

impl Report for Console {
    fn info(&mut self, message: &str) {
        println!("{message}");
    }

    fn warn(&mut self, message: &str) {
        eprintln!("warning: {message}");
    }
}

/// Drops every message.
#[derive(Debug, Default, Clone, Copy)]
pub struct Silent;

impl Report for Silent {
    fn info(&mut self, _message: &str) {}
    fn warn(&mut self, _message: &str) {}
}

/// `value` the way Python prints a float (`2.0`, `-0.7`, `4e-05`, `inf`), so that a message
/// with a number in it reads as it did when Python wrote it.
pub fn python_float(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    let size = value.abs();
    if size == 0.0 || (1e-4..1e16).contains(&size) {
        let text = format!("{value}");
        return if text.contains('.') {
            text
        } else {
            format!("{text}.0")
        };
    }
    // Python writes the exponent with a sign and at least two digits.
    let text = format!("{value:e}");
    let (digits, exponent) = text.split_once('e').unwrap_or((&text, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{digits}e{sign}{:02}", exponent.abs())
}

/// `text` the way Python shows a string in a message (`repr`): in single quotes, or in double
/// quotes if it holds a single quote and no double one, with backslashes doubled.
pub fn python_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut shown = String::with_capacity(text.len() + 2);
    shown.push(quote);
    for c in text.chars() {
        match c {
            '\\' => shown.push_str("\\\\"),
            '\n' => shown.push_str("\\n"),
            '\r' => shown.push_str("\\r"),
            '\t' => shown.push_str("\\t"),
            c if c == quote => {
                shown.push('\\');
                shown.push(c);
            }
            c if c.is_control() => shown.push_str(&format!("\\x{:02x}", c as u32)),
            c => shown.push(c),
        }
    }
    shown.push(quote);
    shown
}

/// `value` rounded to two decimals the way `numpy.round(value, 2)` does it: times 100, to the
/// nearest whole number (a half to the even one), divided by 100.
pub fn rounded_to_cents(value: f64) -> f64 {
    (value * 100.0).round_ties_even() / 100.0
}

/// Keeps the messages in the order they came.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Collected {
    pub infos: Vec<String>,
    pub warnings: Vec<String>,
}

impl Report for Collected {
    fn info(&mut self, message: &str) {
        self.infos.push(message.to_string());
    }

    fn warn(&mut self, message: &str) {
        self.warnings.push(message.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_strings_read_like_python() {
        for (text, shown) in [
            ("all.stl", "'all.stl'"),
            ("", "''"),
            ("it's", "\"it's\""),
            ("say \"hi\"", "'say \"hi\"'"),
            ("it's \"both\"", "'it\\'s \"both\"'"),
            ("C:\\data\\a.obj", "'C:\\\\data\\\\a.obj'"),
            ("a\nb\tc\u{1}", "'a\\nb\\tc\\x01'"),
            ("Zürich", "'Zürich'"),
        ] {
            assert_eq!(python_repr(text), shown);
        }
    }

    #[test]
    fn test_floats_read_like_python() {
        for (value, text) in [
            (2.0, "2.0"),
            (-0.7, "-0.7"),
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1.2000000000000002, "1.2000000000000002"),
            (0.0001, "0.0001"),
            (4e-5, "4e-05"),
            (-2.5e-5, "-2.5e-05"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1.5e16, "1.5e+16"),
            (1.797e308, "1.797e+308"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
        ] {
            assert_eq!(python_float(value), text);
        }
        assert_eq!(python_float(f64::NAN), "nan");
    }

    #[test]
    fn test_rounding_to_two_decimals_like_numpy() {
        assert_eq!(rounded_to_cents(2.675), 2.68);
        assert_eq!(rounded_to_cents(-0.2999999999999998), -0.3);
        assert_eq!(python_float(rounded_to_cents(-4e-5)), "-0.0");
        assert_eq!(rounded_to_cents(f64::MAX), f64::INFINITY);
    }
}
