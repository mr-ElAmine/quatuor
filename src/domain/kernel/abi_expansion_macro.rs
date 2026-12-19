/// Keeps the application's expansion of `abi!`: its Rust items. The builder defines its own `abi_expansion!`, at the
/// same path, that keeps the C tables instead.
macro_rules! abi_expansion {
    (rust { $($rust:tt)* } c { $($c:tt)* }) => {
        $($rust)*
    };
}

pub(crate) use abi_expansion;
