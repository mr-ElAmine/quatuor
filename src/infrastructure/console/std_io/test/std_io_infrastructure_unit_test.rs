use crate::domain::interface::infrastructure::console_infrastructure_interface::ConsoleInfrastructureInterface;
use crate::infrastructure::console::std_io::std_io_infrastructure::StdIoInfrastructure;

#[test]
fn write_err_accepts_an_empty_text() {
    assert_eq!(StdIoInfrastructure.write_err(""), Ok(()));
}
