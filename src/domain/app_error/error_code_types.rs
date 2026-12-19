/// The identity of one failure site: its name, and the module that declares it.
///
/// The fields are public because `error_codes!` builds the value in the owner's module; the rule
/// `No.Manual.Error.Code` refuses a literal anywhere else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ErrorCode {
    pub name: &'static str,
    pub owner: &'static str,
}
