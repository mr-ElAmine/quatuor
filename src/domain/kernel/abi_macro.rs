/// Declares the host–kernel ABI: the constants and the parameter structs that the host and the Metal kernels share.
///
/// The invocation (`src/domain/kernel/kernel_abi_types.rs`) has two expansions, and this macro writes both from its one
/// grammar: the Rust items of the application, and the tables from which `builder/abi_header.rs` writes the kernels'
/// `abi.h`. `abi_expansion!` keeps the one of its crate: the application's keeps the Rust group, and the builder, which
/// `include!`s this file and the invocation at the same paths, defines its own that keeps the C group. The C group
/// names the builder's types; the application never parses it.
///
/// - `shared const NAME = value;` is read by the host and the kernels: it becomes a `pub const NAME: usize`.
/// - `kernel const NAME = value;` is read by the kernels alone: only `abi.h` has it, because rustc refuses an unused
///   constant. A constant moves to `shared` when the host first reads it.
/// - `struct Name { field: u32, … }` becomes a `#[repr(C)]` struct deriving `bytemuck::Pod` and `Zeroable`, with a
///   compile-time check that it has no padding: its size is the sum of its fields'.
///
/// `LAYOUTS` gives each struct's size and field offsets to the layout test, its only reader.
macro_rules! abi {
    (@constant shared $(#[doc = $doc:literal])* $name:ident = $value:expr) => {
        $(#[doc = $doc])*
        pub const $name: usize = $value;
    };
    (@constant kernel $(#[doc = $doc:literal])* $name:ident = $value:expr) => {};
    (
        constants {
            $( $(#[doc = $doc:literal])* $owner:ident const $name:ident = $value:expr; )+
        }
        structs {
            $(
                $(#[doc = $struct_doc:literal])*
                struct $struct_name:ident {
                    $( $(#[doc = $field_doc:literal])* $field:ident: $ty:ty ),+ $(,)?
                }
            )+
        }
    ) => {
        $crate::domain::kernel::abi_expansion_macro::abi_expansion! {
            rust {
                $( $crate::domain::kernel::abi_macro::abi!(@constant $owner $(#[doc = $doc])* $name = $value); )+

                $(
                    $(#[doc = $struct_doc])*
                    #[repr(C)]
                    #[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
                    pub struct $struct_name {
                        $( $(#[doc = $field_doc])* pub $field: $ty, )+
                    }

                    const _: () = assert!(size_of::<$struct_name>() == 0 $( + size_of::<$ty>() )+);
                )+

                #[cfg(test)]
                pub const LAYOUTS: &[(&str, usize, &[(&str, usize)])] = &[$(
                    (stringify!($struct_name), size_of::<$struct_name>(), &[$( (stringify!($field), core::mem::offset_of!($struct_name, $field)) ),+])
                ),+];
            }
            c {
                pub(crate) const CONSTANTS: &[$crate::abi_header::Constant] = &[$(
                    $crate::abi_header::Constant { docs: &[$($doc),*], name: stringify!($name), value: stringify!($value) }
                ),+];

                pub(crate) const STRUCTS: &[$crate::abi_header::Struct] = &[$(
                    $crate::abi_header::Struct {
                        docs: &[$($struct_doc),*],
                        name: stringify!($struct_name),
                        fields: &[$( $crate::abi_header::Field { docs: &[$($field_doc),*], name: stringify!($field), ty: stringify!($ty) } ),+],
                    }
                ),+];
            }
        }
    };
}

pub(crate) use abi;
