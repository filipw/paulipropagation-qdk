// An extension module leaves the symbols of Python to the interpreter that loads it. On macOS the
// linker has to be told so; maturin does that, and this does it for a plain `cargo build`.
fn main() {
    pyo3_build_config::add_extension_module_link_args();
}
