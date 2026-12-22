// The crate's C++: every source the native C door (src/door.cpp) is built
// from, compiled by clang into one static library, `trimkit`. What to compile
// and with which flags is units.rs, which `uv run scripts crate` writes from
// scripts/builder.py, the tables the Python wheels are built by; this file
// only picks the ones for the target and runs the compiler.

use std::collections::BTreeMap;
use std::env;
use std::path::PathBuf;
use std::process::Command;

// One source: C or C++, with its include directories and defines, every path
// relative to the crate. Every one compiles quietly: the gate judges our
// warnings, a user's build has no use for them
struct Unit {
    source: &'static str,
    c: bool,
    includes: &'static [&'static str],
    defines: &'static [&'static str],
}

include!("units.rs");

// The major version of clang that `compiler` is, and whether it is Apple's
fn clang_version(compiler: &str) -> Option<(u32, bool)> {
    let output = Command::new(compiler).arg("--version").output().ok()?;
    let text = String::from_utf8_lossy(&output.stdout);
    let line = text.lines().next()?;
    let apple = line.starts_with("Apple clang");
    let after = line.split("clang version ").nth(1)?;
    let major = after.split('.').next()?.trim().parse().ok()?;
    Some((major, apple))
}

fn main() {
    println!("cargo:rerun-if-changed=units.rs");
    println!("cargo:rerun-if-changed=cpp");
    println!("cargo:rerun-if-env-changed=CXX");
    println!("cargo:rerun-if-env-changed=CC");
    // docs.rs documents the API and links nothing
    if env::var_os("DOCS_RS").is_some() {
        return;
    }
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();

    // clang, of an LLVM the wheels are built and tested with: what this C++
    // is written for, flags and all
    let cxx = env::var("CXX").unwrap_or_else(|_| "clang++".into());
    let cc = env::var("CC").unwrap_or_else(|_| "clang".into());
    for compiler in [&cxx, &cc] {
        let Some((major, apple)) = clang_version(compiler) else {
            panic!("trimkit compiles with clang: `{compiler}` isn't clang. Install clang, or name it in CXX and CC")
        };
        let (name, (lowest, highest)) = if apple { ("Apple clang", APPLE_CLANG) } else { ("clang", LLVM) };
        assert!(
            major >= lowest,
            "trimkit compiles with {name} {lowest} or newer: `{compiler}` is {major}. Name a newer one in CXX and CC"
        );
        if major > highest {
            println!("cargo:warning=trimkit is tested with {name} up to {highest}: `{compiler}` is {major}");
        }
    }

    // the flags for this target, as the wheel for it is built
    let mut flags: Vec<&str> = platform_flags(&os, &arch).to_vec();
    if target_env == "msvc" {
        // the C and C++ runtimes Rust's own code links: static only with crt-static
        let static_runtime = features.split(',').any(|f| f == "crt-static");
        flags.push(if static_runtime { "-fms-runtime-lib=static" } else { "-fms-runtime-lib=dll" });
    }
    flags.push(VERSION_DEFINE);

    // the units in groups of one set of flags, each group compiled at once
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let mut groups: BTreeMap<_, Vec<&str>> = BTreeMap::new();
    for unit in UNITS {
        groups.entry((unit.c, unit.includes, unit.defines)).or_default().push(unit.source);
    }
    // each group on a thread of its own, cc compiling its files at once too
    let (cxx, cc, flags, root) = (cxx.as_str(), cc.as_str(), &flags, &root);
    let objects: Vec<PathBuf> = std::thread::scope(|scope| {
        let running: Vec<_> = groups
            .iter()
            .map(|(&(c, includes, defines), sources)| {
                scope.spawn(move || {
                    let mut build = cc::Build::new();
                    build
                        .compiler(if c { cc } else { cxx })
                        .cpp(!c)
                        .opt_level(3)
                        .debug(false)
                        .warnings(false)
                        .extra_warnings(false)
                        .cargo_metadata(false)
                        .flag("-w");
                    for flag in flags.iter().copied() {
                        let cxx_only = flag.starts_with("-std=") || flag == "-fvisibility-inlines-hidden";
                        if !(c && cxx_only) {
                            build.flag(flag);
                        }
                    }
                    if c {
                        build.flag("-std=gnu11");
                    }
                    for include in includes {
                        build.flag("-isystem").flag(root.join(include).to_str().unwrap());
                    }
                    for define in defines {
                        let (name, value) = define.split_once('=').unwrap_or((define, ""));
                        build.define(name, (!value.is_empty()).then_some(value));
                    }
                    for source in sources {
                        build.file(root.join(source));
                    }
                    build.compile_intermediates()
                })
            })
            .collect();
        running.into_iter().flat_map(|group| group.join().unwrap()).collect()
    });

    // one archive of every object, and the C++ runtime it needs
    cc::Build::new().compiler(cxx).cpp(true).objects(objects).compile("trimkit");
    // the Vulkan loader is looked for with dlopen, which glibc before 2.34 keeps in libdl
    if os == "linux" && target_env == "gnu" {
        println!("cargo:rustc-link-lib=dl");
    }
}
