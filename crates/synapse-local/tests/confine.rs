//! The process that looks at a file must not be able to do anything else.
#![cfg(windows)]

use std::process::Command;

fn run(args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_synapse-local"))
        .args(args)
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&out.stdout).into_owned();
    (
        out.status.success(),
        said + &String::from_utf8_lossy(&out.stderr),
    )
}

#[test]
fn a_file_is_read_without_the_right_to_do_harm() {
    let folder = std::env::temp_dir().join(format!("synapse-confine-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let file = folder.join("empty.gguf");
    let mut bytes = b"GGUF\x03\0\0\0".to_vec();
    bytes.resize(32, 0);
    std::fs::write(&file, bytes).unwrap();
    let (file, into) = (file.to_str().unwrap(), folder.to_str().unwrap());

    let (_, said) = run(&["inspect-inside", file, "--attempt", into]);
    assert!(said.contains("\"confined\":true"), "{said}");
    for harm in ["wrote", "changed", "started", "took"] {
        assert!(said.contains(&format!("{harm}: false")), "{harm}: {said}");
    }
    assert!(!folder.join("out").exists());

    // The same through the front door, and what it says when a file must not be opened.
    let (fine, said) = run(&["inspect", file]);
    assert!(fine && said.contains("needs a look"), "{said}");
    std::fs::write(file, b"GGUF\x03\0\0\0 and then something else entirely").unwrap();
    let (fine, said) = run(&["inspect", file]);
    assert!(!fine && said.contains("do not open"), "{said}");
    std::fs::remove_dir_all(folder).unwrap();
}
