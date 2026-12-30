# AGENTS.md

## Coding Style

* Prioritize readability. Prefer simple, concise implementations when they achieve the same result.
* Avoid excessive checks and defensive programming for cases that are not expected in normal use.
* Use blank lines to separate logically distinct blocks of code.
* Set default values only when they represent a sensible default behavior. Do not provide defaults for values that callers should specify explicitly.

## Design and Implementation

* Avoid forcing shared abstractions for implementations that happen to be similar today but may diverge in the future.
* Choose class names that reflect their actual responsibilities.
* Implement operations that benefit from independent execution as separate scripts or functions.
* Place validation checks where they do not interfere with users' actual workflows.
* When compatibility with trained models is required, consider making compatibility behavior explicitly selectable.

## Testing

* Follow the repository's existing test organization, directory structure, and coding style.
* Use the smallest models and random data needed for testing, and run tests on the CPU whenever possible.
* Test only the operations directly relevant to the behavior being verified.
* Do not combine unrelated verification objectives in a single test.
* Use `pytest.mark.parametrize` to cover different test conditions.
* Avoid unnecessary skips and environment-dependent branches.

## README and Documentation

* Write from the perspective of a first-time end user.
* Prioritize the information users need, such as setup instructions, usage examples, and key configuration options.
* Avoid adding implementation details, internal checks, or unusual workflows that are unnecessary for normal use.
* Do not update the README or documentation merely because the code has changed.
* Distinguish developer-facing information from end-user documentation.
