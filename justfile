# Run `just` to list recipes; CI runs the same checks.
default:
    @just --list

fmt:
    cargo fmt --all
    taplo fmt

lint:
    cargo fmt --all -- --check
    cargo clippy --workspace --all-targets -- -D warnings
    taplo check
    taplo fmt --check
    yamllint .
    python3 scripts/check_comment_length.py

test:
    cargo test --workspace

deny:
    cargo deny check

# Regenerate committed JSON schemas and golden files after an intended change.
update-golden:
    SHAKEDOWN_UPDATE_GOLDEN=1 cargo test --workspace
