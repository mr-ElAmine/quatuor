#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Effort {
    XHigh,
    #[default]
    High,
    Low,
    Off,
}

impl Effort {
    pub fn name(self) -> &'static str {
        match self {
            Effort::XHigh => "xhigh",
            Effort::High => "high",
            Effort::Low => "low",
            Effort::Off => "off",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Message {
    role: Role,
    content: String,
    reasoning: Option<String>,
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self { role, content: content.into(), reasoning: None }
    }

    pub fn role(&self) -> Role {
        self.role
    }

    pub fn content(&self) -> &str {
        &self.content
    }

    pub fn reasoning(&self) -> Option<&str> {
        self.reasoning.as_deref()
    }
}
