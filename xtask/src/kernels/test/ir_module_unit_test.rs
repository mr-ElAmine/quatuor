use crate::kernels::ir_module_types::IrModule;

/// Two kernels; `scale` reads a threadgroup global and calls a helper. Numbering and names follow the order of the file.
const MODULE: &str = r#"; ModuleID = '/one/path/column.metal'
source_filename = "/one/path/column.metal"
target triple = "air64_v28-apple-macosx26.0.0"

%struct.Params = type { i32, i32 }

@_ZZ5scaleILi0EE5stage = internal unnamed_addr addrspace(3) global [4 x float] undef, align 4

; Function Attrs: convergent nounwind
define void @other(float addrspace(1)* %0) local_unnamed_addr #0 {
  store float 1.0, float addrspace(1)* %0, align 4, !tbaa !9
  ret void
}

define internal fastcc float @_Z6helperILi0EEff(float %0) unnamed_addr #1 {
  %2 = fmul fast float %0, 2.0
  ret float %2
}

; Function Attrs: convergent nounwind
define void @scale(float addrspace(1)* %0, %struct.Params addrspace(2)* %1) local_unnamed_addr #0 {
  %3 = load float, float addrspace(1)* %0, align 4, !tbaa !9 ; a comment
  %4 = tail call fastcc float @_Z6helperILi0EEff(float %3) #2
  store float %4, float addrspace(3)* getelementptr ([4 x float], [4 x float] addrspace(3)* @_ZZ5scaleILi0EE5stage, i64 0, i64 0), align 4, !tbaa !9
  tail call void @air.wg.barrier(i32 2, i32 1) #2
  ret void
}

declare void @air.wg.barrier(i32, i32) local_unnamed_addr #2

attributes #0 = { convergent nounwind }
attributes #1 = { mustprogress nounwind }
attributes #2 = { nounwind }

!air.kernel = !{!0, !3}
!air.compile_options = !{!5}
!air.source_file_name = !{!6}

!0 = !{void (float addrspace(1)*)* @other, !1, !2}
!1 = !{}
!2 = !{!7}
!3 = !{void (float addrspace(1)*, %struct.Params addrspace(2)*)* @scale, !1, !4}
!4 = !{!7, !8}
!5 = !{!"air.compile.fast_math_enable"}
!6 = !{!"/one/path/column.metal"}
!7 = !{i32 0, !"air.buffer", !"air.arg_name", !"x;y"}
!8 = !{i32 1, !"air.buffer", !"air.arg_name", !"p"}
!9 = !{!10, !10, i64 0}
!10 = !{!"float", !11, i64 0}
!11 = !{!"Simple C++ TBAA"}
"#;

/// The same `scale` from another file: another path, metadata numbers, attribute numbers, global and type names, and order.
const RENUMBERED: &str = r#"; ModuleID = '/another/path/column.metal'
source_filename = "/another/path/column.metal"
target triple = "air64_v28-apple-macosx26.0.0"

%struct.Params.3 = type { i32, i32 }

@_ZZ5scaleEE5stage = internal unnamed_addr addrspace(3) global [4 x float] undef, align 4

declare void @air.wg.barrier(i32, i32) local_unnamed_addr #7

define internal fastcc float @_Z6helperEff(float %0) unnamed_addr #4 {
  %2 = fmul fast float %0, 2.0
  ret float %2
}

define void @scale(float addrspace(1)* %0, %struct.Params.3 addrspace(2)* %1) local_unnamed_addr #3 {
  %3 = load float, float addrspace(1)* %0, align 4, !tbaa !21
  %4 = tail call fastcc float @_Z6helperEff(float %3) #7
  store float %4, float addrspace(3)* getelementptr ([4 x float], [4 x float] addrspace(3)* @_ZZ5scaleEE5stage, i64 0, i64 0), align 4, !tbaa !21
  tail call void @air.wg.barrier(i32 2, i32 1) #7
  ret void
}

attributes #3 = { convergent nounwind }
attributes #4 = { mustprogress nounwind }
attributes #7 = { nounwind }

!air.kernel = !{!30}
!air.compile_options = !{!35}
!air.source_file_name = !{!36}

!21 = !{!22, !22, i64 0}
!22 = !{!"float", !23, i64 0}
!23 = !{!"Simple C++ TBAA"}
!30 = !{void (float addrspace(1)*, %struct.Params.3 addrspace(2)*)* @scale, !31, !32}
!31 = !{}
!32 = !{!33, !34}
!33 = !{i32 0, !"air.buffer", !"air.arg_name", !"x;y"}
!34 = !{i32 1, !"air.buffer", !"air.arg_name", !"p"}
!35 = !{!"air.compile.fast_math_enable"}
!36 = !{!"/another/path/column.metal"}
"#;

fn canonical(text: &str, kernel: &str) -> String {
    IrModule::parse(text).expect("the module parses").canonical(kernel).expect("the kernel exists")
}

#[test]
fn the_kernels_come_from_air_kernel() {
    let module = IrModule::parse(MODULE).expect("the module parses");
    assert_eq!(module.kernels().collect::<Vec<_>>(), ["other", "scale"]);
}

#[test]
fn numbering_names_paths_and_comments_do_not_count() {
    assert_eq!(canonical(MODULE, "scale"), canonical(RENUMBERED, "scale"));
}

#[test]
fn a_kernel_keeps_only_what_it_reaches() {
    let scale = canonical(MODULE, "scale");
    assert!(scale.contains("define internal fastcc float @g0(float %0)"));
    assert!(scale.contains("declare void @air.wg.barrier(i32, i32) local_unnamed_addr #1"));
    assert!(scale.contains("%t0 = type { i32, i32 }"));
    assert!(!scale.contains("@other"));
    assert!(!scale.contains("path"));
    assert!(!scale.contains("comment"));
}

#[test]
fn a_string_keeps_its_semicolon() {
    assert!(canonical(MODULE, "scale").contains(r#"!"x;y""#));
}

#[test]
fn a_changed_constant_changes_the_kernel() {
    let changed = RENUMBERED.replace("fmul fast float %0, 2.0", "fmul fast float %0, 3.0");
    assert_ne!(canonical(MODULE, "scale"), canonical(&changed, "scale"));
}

#[test]
fn a_changed_metadata_node_changes_the_kernel() {
    let changed = RENUMBERED.replace(r#"!34 = !{i32 1, !"air.buffer", !"air.arg_name", !"p"}"#, r#"!34 = !{i32 2, !"air.buffer", !"air.arg_name", !"p"}"#);
    assert_ne!(canonical(MODULE, "scale"), canonical(&changed, "scale"));
}

#[test]
fn a_changed_attribute_group_changes_the_kernel() {
    let changed = RENUMBERED.replace("attributes #4 = { mustprogress nounwind }", "attributes #4 = { nounwind }");
    assert_ne!(canonical(MODULE, "scale"), canonical(&changed, "scale"));
}

#[test]
fn a_changed_type_changes_the_kernel() {
    let changed = RENUMBERED.replace("%struct.Params.3 = type { i32, i32 }", "%struct.Params.3 = type { i32, float }");
    assert_ne!(canonical(MODULE, "scale"), canonical(&changed, "scale"));
}

#[test]
fn a_changed_global_changes_the_kernel() {
    let changed = RENUMBERED.replace("global [4 x float] undef", "global [8 x float] undef");
    assert_ne!(canonical(MODULE, "scale"), canonical(&changed, "scale"));
}
