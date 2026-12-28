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
