# CLAUDE.md

## Rust crate (`relama/`)

- Run `cargo fmt` before committing. CI enforces `cargo fmt --check` (Format step in ci.yml); a formatting slip fails the build.
- Commits touch this crate only under `relama/`; the repo root holds config/templates/docs.