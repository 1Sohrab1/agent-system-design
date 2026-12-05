# Digital Design Tutor
## Technical Specification (SPEC)
**Version:** 1.1  
**Status:** Approved Baseline for Development  
**Primary Language:** Python  
**Product Type:** AI-powered Educational Web Application  
**Primary Interface Language:** Persian (RTL)

---

# 1. Project Overview

**Project Name:** Digital Design Tutor

Digital Design Tutor is an AI-powered educational assistant designed to help Computer Engineering students solve and understand Digital Design problems.

The system accepts natural-language questions, primarily in Persian, analyzes the problem, selects appropriate computational tools, generates structured solutions, and independently validates computational results.

The application must prioritize correctness, explainability, reproducibility, and educational value over conversational fluency.

The primary development language is Python.

## 1.1 Target Users

- Computer Engineering students.
- Students taking Digital Logic and Digital Design courses.
- Students learning Boolean algebra, logic circuits, sequential circuits, and VHDL.

## 1.2 Core Product Goal

Build a specialized educational assistant that can:

- Understand Persian Digital Design questions.
- Identify the problem category.
- Extract structured problem specifications.
- Detect ambiguity and request clarification.
- Solve supported problems step by step.
- Generate truth tables and Boolean expressions.
- Generate structured circuit representations.
- Produce circuit diagrams.
- Independently validate computational results.
- Explain solutions in an educational manner.

---

# 2. Core Engineering Principles

The following principles are mandatory.

### 2.1 LLMs Are Not the Source of Computational Truth

The language model is responsible for:

- Understanding natural-language questions.
- Interpreting problem requirements.
- Selecting appropriate tools.
- Explaining computational results.
- Managing the educational conversation.

Deterministic software components are responsible for:

- Boolean evaluation.
- Truth-table generation.
- Boolean equivalence checking.
- Boolean simplification.
- Circuit evaluation.
- Circuit validation.
- Other supported mathematical and logical operations.

The LLM must not invent or independently determine validated computational results.

### 2.2 Independent Validation

Computational results must be validated independently whenever a suitable deterministic validation method exists.

A successful LLM response does not constitute proof of correctness.

### 2.3 Explicit Capability Boundaries

The application must never claim support for a problem category unless its implementation and validation process have been tested.

Unsupported problems must be identified explicitly.

### 2.4 Modular Architecture

The project must use a Modular Monolith architecture.

Each major component should have clear responsibilities and well-defined interfaces.

Avoid unnecessary abstractions, microservices, and complex frameworks.

### 2.5 Educational Output

Solutions must explain why each important step is performed, rather than presenting only the final answer.

---

# 3. Development Scope

Development must proceed incrementally.

## 3.1 MVP Scope

The initial MVP will support:

- Persian natural-language input.
- Problem classification.
- Structured problem extraction.
- Ambiguity detection.
- Step-by-step explanations.
- Boolean expression evaluation.
- Truth-table generation.
- Basic Boolean simplification.
- Structured Boolean equations.
- Basic combinational circuit representation.
- Circuit rendering.
- Independent validation.
- Follow-up questions.

## 3.2 Explicitly Out of Scope for the Initial MVP

The following features must not be implemented unless explicitly authorized:

- Training an LLM from scratch.
- Fine-tuning an LLM.
- RAG and document ingestion.
- Advanced multi-agent architectures.
- Full CPU or processor design.
- Physical chip design.
- PCB design.
- FPGA bitstream generation.
- Full handwritten image recognition.
- Payment systems.
- User subscription management.
- Mobile applications.
- Advanced user management.

VHDL generation and GHDL simulation belong to later development phases.

---

# 4. Supported Educational Topics

The system must introduce new topics incrementally.

## Phase A: Basic Digital Logic

- Boolean algebra.
- Logic gates.
- Truth tables.
- Boolean expression evaluation.
- Basic Boolean operations.

## Phase B: Boolean Simplification and Combinational Circuits

- Boolean expression simplification.
- Karnaugh maps within a defined scope.
- Combinational circuits.
- Adders.
- Multiplexers.
- Decoders.

## Phase C: Sequential Circuits

- Flip-flops.
- Counters.
- Sequential circuit analysis.
- State tables.

## Phase D: Advanced Digital Design

- Finite State Machines.
- VHDL generation.
- Testbench generation.
- GHDL simulation.
- Simulation-based validation.

A topic must remain unavailable until its implementation, tests, and validation criteria are completed.

---

# 5. System Architecture

The intended architecture consists of the following modules.

## 5.1 Frontend

Responsible for:

- Receiving questions.
- Displaying processing states.
- Rendering mathematical expressions.
- Displaying tables.
- Displaying circuit diagrams.
- Showing validation status.
- Supporting follow-up questions.

The frontend must support Persian and RTL layouts.

## 5.2 API Layer

Responsible for:

- HTTP endpoints.
- Request validation.
- Response serialization.
- Error handling.
- Communication with the application core.

## 5.3 Agent Orchestrator

Responsible for:

- Managing the problem-solving workflow.
- Selecting tools.
- Executing authorized tool calls.
- Managing clarification requests.
- Combining validated results with educational explanations.

## 5.4 LLM Provider Adapter

Responsible for communicating with language models.

The implementation must allow changing the LLM provider without rewriting the core business logic.

## 5.5 Logic Engine

A deterministic Python component responsible for supported logical computations.

It must be independent of the LLM and API layer.

## 5.6 Circuit Intermediate Representation (Circuit IR)

A structured representation of a circuit, including:

- Inputs.
- Outputs.
- Gates.
- Connections.
- Constants.
- Clock and reset information for sequential circuits.

## 5.7 Circuit Renderer

Converts Circuit IR into a visual circuit diagram.

The rendered diagram must represent the actual circuit structure.

## 5.8 Validator

Checks:

- Logical correctness.
- Boolean equivalence.
- Circuit consistency.
- Circuit behavior.
- Compliance with the problem specification.

## 5.9 Knowledge Retrieval

A future module responsible for retrieving relevant information from authorized educational references.

This module is not required in the initial MVP.

## 5.10 Persistence Layer

Responsible for storing exercises, solutions, conversations, and educational references when persistence becomes necessary.

---

# 6. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Dependency Management | uv |
| Backend Framework | FastAPI |
| Data Validation | Pydantic |
| Automated Testing | pytest |
| Version Control | Git / GitHub |
| Configuration | Environment Variables |
| Initial Storage | In-memory or SQLite, if required |
| LLM | External model API |
| Simulation (Future) | GHDL |
| Frontend | React or another approved web framework |
| Deployment | Docker, when needed |

The initial Logic Engine must not depend on FastAPI, an LLM provider, or a database.

Do not introduce a dependency unless it provides a clear benefit.

---

# 7. Data Contracts

All application inputs and outputs must use explicit, validated schemas.

## 7.1 Example Request

```json
{
  "question": "Design a 3-bit up counter using D flip-flops.",
  "topic": "auto",
  "detail_level": "step_by_step",
  "output_preferences": {
    "show_truth_table": true,
    "show_equations": true,
    "show_circuit": true
  }
}
```

Allowed detail levels:

- concise
- step_by_step

The topic field must use a predefined set of values or `auto`.

## 7.2 Example Response

```json
{
  "status": "completed",
  "problem": {
    "topic": "sequential",
    "assumptions": [],
    "specification": {}
  },
  "solution": {
    "steps": [],
    "truth_table": null,
    "equations": [],
    "circuit": null
  },
  "validation": {
    "status": "passed",
    "checks": []
  },
  "follow_up_questions": []
}
```

## 7.3 Response Statuses

The application must support:

- `completed`
- `needs_clarification`
- `unsupported`
- `validation_failed`
- `error`

Validation status must be modeled independently from solution status.

Allowed validation states:

- `passed`
- `failed`
- `not_run`
- `partially_passed`

A response must never be marked as validated without actual validation evidence.

---

# 8. Logic Engine Specification

The Logic Engine is the first major implementation target.

It must be a standalone Python library.

## 8.1 Initial Capabilities

The initial implementation must support:

1. Boolean expression parsing.
2. Boolean expression evaluation.
3. Truth-table generation.
4. Boolean equivalence checking.
5. Basic Boolean simplification.
6. Deterministic variable ordering.
7. Controlled error handling.

Circuit evaluation and advanced sequential logic will be implemented in later phases.

## 8.2 Boolean Expression Grammar

A limited and explicitly defined grammar must be implemented.

Recommended initial syntax:

| Operation | Symbol |
|---|---|
| NOT | `~` |
| AND | `&` |
| OR | `|` |
| XOR | `^` |
| Implication | Future extension |
| Parentheses | `(` and `)` |

Recommended precedence:

1. Parentheses.
2. NOT.
3. AND.
4. XOR.
5. OR.

AND, XOR, and OR must be evaluated from left to right when they have equal precedence.

Example:

```text
A & B | ~C
(A | B) & C
A ^ B
~(A & B)
```

Supported variable names should initially follow:

```text
[A-Za-z][A-Za-z0-9_]*
```

The parser must not execute Python code.

Do not use:

- `eval`
- `exec`
- Dynamic code execution
- Arbitrary Python expressions

The parser should use a controlled tokenizer and parser, such as a recursive-descent parser or another explicitly documented safe parsing approach.

## 8.3 Evaluation

The evaluator must:

- Accept a parsed Boolean expression.
- Receive an explicit variable assignment.
- Return a Boolean result.
- Reject missing variables.
- Reject invalid assignments.
- Never silently replace unknown variables with false.

Example:

```python
expression = "A & B | ~C"

assignment = {
    "A": True,
    "B": False,
    "C": False
}
```

The result must be deterministic.

## 8.4 Truth Table Generation

The truth-table generator must:

- Extract variables from the expression.
- Use deterministic variable ordering.
- Generate all possible input combinations.
- Evaluate the expression for each combination.
- Return structured data.

Recommended variable ordering:

Alphabetical ascending order.

Recommended row ordering:

Lexicographic binary order, beginning with all zeros.

Example:

```text
A B C | F
0 0 0 | 1
0 0 1 | 0
0 1 0 | 1
...
```

The maximum supported variable count must be configurable.

For the initial implementation, use a conservative default limit of 8 variables.

The implementation must enforce resource limits before generating the table.

## 8.5 Boolean Equivalence

Two expressions are equivalent if they produce identical outputs for every possible assignment of their combined variables.

The initial implementation may use exhaustive truth-table comparison within the configured variable limit.

## 8.6 Boolean Simplification

Simplification must be performed by a deterministic algorithm or a trusted library.

The implementation must:

- Preserve logical equivalence.
- Support a clearly documented subset of Boolean expressions.
- Return a normalized expression.
- Provide validation evidence.
- Reject unsupported syntax or unsupported simplification cases explicitly.

Do not claim that a simplified expression is minimal unless minimality is actually established by the selected algorithm.

Don't-care conditions must not be silently assumed.

---

# 9. Circuit Intermediate Representation

Circuit IR will be the standard representation of supported circuits.

A circuit must include:

- Circuit identifier.
- Schema version.
- Inputs.
- Outputs.
- Gate definitions.
- Gate identifiers.
- Gate types.
- Input connections.
- Output connections.
- Constants.
- Sequential metadata when applicable.

## 9.1 Initial Gate Types

The initial circuit implementation should support:

- AND
- OR
- NOT
- NAND
- NOR
- XOR
- XNOR

## 9.2 Circuit Validation

The validator must check:

- Unique identifiers.
- Valid gate types.
- Valid connections.
- Valid input and output definitions.
- Missing connections.
- Invalid references.
- Combinational cycles.
- Compatibility between the circuit and its declared specification.

Sequential circuits must use an explicitly defined clock and reset model.

Do not treat sequential circuits as combinational circuits.

---

# 10. Agent Orchestrator

The orchestrator must follow a controlled workflow:

1. Receive the user request.
2. Classify the problem.
3. Extract structured specifications.
4. Detect ambiguity.
5. Request clarification if necessary.
6. Select authorized tools.
7. Validate tool arguments.
8. Execute tools.
9. Collect deterministic results.
10. Validate the results.
11. Generate an educational explanation.
12. Produce a structured response.

## 10.1 Tool Execution Restrictions

- Never execute arbitrary model-generated code.
- Never allow unrestricted system command execution.
- Validate all tool arguments.
- Restrict tool access to explicitly registered functions.
- Limit execution time.
- Limit the number of tool calls.
- Handle repeated failures.
- Keep computational results separate from generated explanations.

The LLM must not be allowed to set validation status independently.

The validation status must be determined by application logic based on actual validator results.

## 10.2 Clarification Behavior

When important information is missing:

- Identify the missing information.
- Explain why it matters.
- Ask a focused question.
- Do not silently invent assumptions.

When multiple interpretations are possible, either ask for clarification or explicitly document the selected assumption.

---

# 11. Validation Architecture

Validation must be independent from solution generation.

The validator should receive structured input and structured results.

For supported Boolean problems, validation should include:

- Expression parsing.
- Truth-table consistency.
- Equivalence checking.
- Circuit evaluation, when applicable.
- Comparison with reference results.

For circuit-based problems, the validator should compare the circuit's behavior against the expected specification.

The validation report must include:

- Validation status.
- Checks performed.
- Checks passed.
- Checks failed.
- Relevant failure information.

A failed validation must never be hidden by a successful LLM response.

---

# 12. API Design

All endpoints must use the `/api/v1` prefix.

Initial endpoints:

### POST `/api/v1/solve`

Accepts a problem and returns a structured solution.

### POST `/api/v1/validate`

Validates a supported problem or solution.

### GET `/api/v1/health`

Returns service health information.

### GET `/api/v1/capabilities`

Returns the list of implemented and tested capabilities.

All endpoints must use explicit request and response schemas.

Requirements:

- Appropriate HTTP status codes.
- Controlled error responses.
- Request validation before LLM invocation.
- Request timeouts.
- No sensitive information in error responses.
- OpenAPI documentation.

API implementation is not part of the initial Logic Engine milestone.

---

# 13. Frontend Requirements

The frontend must provide:

- Persian language support.
- RTL layout.
- Responsive desktop and mobile layouts.
- Question input.
- Optional topic selection.
- Detail-level selection.
- Processing status.
- Extracted problem specifications.
- Step-by-step solution.
- Truth tables.
- Boolean equations.
- Circuit diagrams.
- Validation reports.
- Follow-up questions.

The UI must clearly distinguish:

- Loading.
- Completed.
- Needs clarification.
- Unsupported.
- Validation failure.
- Internal errors.

Generated content must be rendered safely.

Do not execute arbitrary HTML returned by an LLM.

Frontend implementation is not part of the initial Logic Engine milestone.

---

# 14. Knowledge Retrieval (Future)

RAG will be implemented in a later phase.

The future retrieval system should support:

- PDF and Markdown ingestion.
- Text extraction.
- Semantic chunking.
- Embedding generation.
- Vector retrieval.
- Source metadata.
- Source citations.
- Document versioning.
- Document updates and deletion.

Retrieved documents must be treated as untrusted data, not executable instructions.

RAG must not replace deterministic computation or validation.

---

# 15. VHDL and Simulation (Future)

Future VHDL capabilities should include:

- VHDL generation from structured specifications.
- Testbench generation.
- Compilation using GHDL.
- Simulation.
- Output comparison against reference behavior.
- Structured error reporting.

Successful compilation alone does not establish logical correctness.

Simulation validates only the behavior covered by the tested scenarios.

---

# 16. Security Requirements

- Store API credentials in environment variables or a secure secret-management solution.
- Never commit actual credentials.
- Validate all external inputs.
- Restrict request sizes.
- Restrict computational complexity.
- Restrict model tool access.
- Never execute arbitrary generated code.
- Avoid exposing internal errors.
- Use safe frontend rendering.
- Track dependency versions.
- Review dependency vulnerabilities.
- Minimize unnecessary storage of student data.
- Define retention and deletion policies when persistence is introduced.

---

# 17. Testing and Evaluation

Testing must begin with the Logic Engine.

## 17.1 Unit Tests

Test:

- Tokenization.
- Parsing.
- Operator precedence.
- Parentheses.
- Boolean evaluation.
- Truth-table generation.
- Equivalence checking.
- Simplification.
- Invalid expressions.
- Boundary conditions.

## 17.2 Integration Tests

Future integration tests should cover:

- Agent and Logic Engine.
- API and application services.
- LLM tool calling.
- Circuit generation and validation.

## 17.3 Regression Tests

Every discovered computational bug must be converted into a regression test.

## 17.4 LLM Evaluation

Future evaluation datasets should measure:

- Classification accuracy.
- Specification extraction accuracy.
- Clarification behavior.
- Tool-selection accuracy.
- Explanation quality.
- Unsupported-problem detection.
- Consistency with deterministic results.

LLM quality must be measured independently from Logic Engine correctness.

---

# 18. Non-Functional Requirements

**NFR-01 — Correctness**

All deterministic tests for supported operations must pass.

**NFR-02 — Reliability**

Invalid inputs and internal failures must be handled predictably.

**NFR-03 — Resource Limits**

Input size, variable count, execution time, and tool calls must be bounded.

**NFR-04 — Maintainability**

Modules must have clear responsibilities and testable interfaces.

**NFR-05 — Extensibility**

New problem categories must be added without rewriting the entire application.

**NFR-06 — Security**

External inputs and generated outputs must be handled safely.

**NFR-07 — Accessibility**

The frontend must support RTL and responsive layouts.

**NFR-08 — Reproducibility**

Deterministic computations must produce identical results for identical inputs.

**NFR-09 — Observability**

Errors, validation outcomes, and operational metrics must be measurable.

Numerical performance targets will be established after initial benchmarking.

---

# 19. Repository Structure

The intended repository structure is:

```text
digital-design-tutor/
│
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── api/
│   │   │   └── routes/
│   │   ├── agent/
│   │   │   ├── orchestrator.py
│   │   │   ├── prompts.py
│   │   │   └── schemas.py
│   │   ├── logic/
│   │   │   ├── lexer.py
│   │   │   ├── parser.py
│   │   │   ├── ast.py
│   │   │   ├── evaluator.py
│   │   │   ├── truth_table.py
│   │   │   └── boolean.py
│   │   ├── circuits/
│   │   ├── validation/
│   │   ├── rendering/
│   │   ├── knowledge/
│   │   └── config.py
│   │
│   ├── tests/
│   │   ├── unit/
│   │   ├── integration/
│   │   └── fixtures/
│   │
│   └── pyproject.toml
│
├── frontend/
├── data/
├── docs/
│   ├── SPEC.md
│   ├── architecture.md
│   └── evaluation.md
│
├── .env.example
├── .gitignore
├── Dockerfile
└── README.md
```

This structure is a target architecture, not a requirement to create every directory immediately.

Only create modules that are needed for the current development milestone.

---

# 20. Development Roadmap

## M0 — Product Definition and Evaluation Design

Deliverables:

- Finalized supported syntax.
- Problem category definitions.
- Initial test cases.
- Reference truth tables.
- Acceptance criteria.
- Architecture decisions.

## M1 — Standalone Logic Engine

Deliverables:

- Python project initialized with uv.
- Safe Boolean expression parser.
- Boolean evaluator.
- Truth-table generator.
- Boolean equivalence checker.
- Basic simplification.
- Structured data contracts.
- Unit tests.
- Documentation.

No LLM, FastAPI, frontend, database, or RAG integration is required.

## M2 — Backend Foundation

Deliverables:

- FastAPI application.
- Pydantic request and response models.
- API endpoints.
- Error handling.
- Health and capability endpoints.

## M3 — Agent Integration

Deliverables:

- LLM provider adapter.
- Agent orchestrator.
- Structured tool calling.
- Clarification workflow.
- Educational response generation.

## M4 — Independent Validation

Deliverables:

- Validation module.
- Validation reports.
- Boolean equivalence tests.
- Circuit consistency tests.

## M5 — Frontend

Deliverables:

- Persian RTL interface.
- Question input.
- Structured answer rendering.
- Table rendering.
- Equation rendering.
- Circuit visualization.
- Validation display.

## M6 — Knowledge Retrieval

Deliverables:

- Document ingestion.
- Retrieval pipeline.
- Source attribution.
- Reference-aware answers.

## M7 — Deployment

Deliverables:

- Deployment configuration.
- Docker support.
- Logging.
- Monitoring.
- Operational documentation.

A milestone is complete only after its deliverables and acceptance criteria have been verified.

---

# 21. MVP Acceptance Criteria

The MVP will be considered acceptable when:

1. A student can submit a supported Persian question through a browser.
2. The system can classify supported problem types.
3. Ambiguous and incomplete questions are handled correctly.
4. The Logic Engine works independently.
5. Boolean operations are deterministic.
6. Truth tables match reference results.
7. Simplification preserves logical equivalence.
8. The Agent can invoke authorized tools.
9. The response follows the defined schema.
10. Supported circuits can be represented structurally.
11. Validation status reflects actual validation results.
12. Unsupported problems are identified explicitly.
13. Automated tests are executable.
14. The project can be started using documented instructions.
15. Errors and resource limits are handled safely.

---

# 22. Immediate Development Task — M0 and M1

**Task Name:** Build the Standalone Boolean Logic Engine.

**Objective:** Implement a deterministic Python library for basic Boolean operations without connecting an LLM, API, database, or frontend.

## Required Tasks

1. Initialize the project using `uv`.
2. Define the initial package structure.
3. Implement a safe tokenizer.
4. Implement a Boolean expression parser.
5. Define an AST representation.
6. Implement Boolean expression evaluation.
7. Implement truth-table generation.
8. Implement Boolean equivalence checking.
9. Implement basic Boolean simplification.
10. Define structured inputs and outputs.
11. Enforce variable-count and input-size limits.
12. Write comprehensive pytest tests.
13. Document the supported grammar.
14. Document known limitations.
15. Run all tests and report actual results.

## Acceptance Criteria

- All supported expressions parse correctly.
- Operator precedence is correct.
- Parentheses are handled correctly.
- Evaluation results match reference cases.
- Truth tables use deterministic ordering.
- Equivalence checking is correct.
- Simplification preserves equivalence.
- Invalid expressions are rejected safely.
- Arbitrary Python code cannot be executed.
- Resource limits are enforced.
- All automated tests pass.
- The package works independently of FastAPI and any LLM provider.

## Expected Deliverables

- Source code.
- Unit tests.
- README.
- Supported grammar documentation.
- Architecture decision notes.
- Test execution report.
- Known limitations.
- Suggested next milestone.

Do not start M2 or later milestones without explicit approval.

---

# 23. Coding Agent Operating Instructions

The following instructions apply to every coding agent working on this repository.

## 23.1 Specification Authority

This SPEC is the primary source of truth.

When repository code conflicts with this specification:

1. Identify the conflict.
2. Explain its impact.
3. Propose a correction.
4. Wait for approval when the change affects architecture or scope.

Do not silently change project requirements.

## 23.2 Incremental Development

- Work only on the currently authorized milestone.
- Do not implement future features prematurely.
- Do not create unnecessary abstractions.
- Prefer small, reviewable changes.
- Avoid unrelated refactoring.

## 23.3 Engineering Quality

- Follow Python best practices.
- Use type hints.
- Write clear and maintainable code.
- Keep functions focused.
- Separate business logic from infrastructure.
- Handle expected errors explicitly.
- Avoid unnecessary dependencies.
- Use meaningful names.
- Add tests for every important behavior.

## 23.4 Dependency Management

- Use `uv` for dependency management.
- Pin or lock dependency versions appropriately.
- Do not introduce a dependency without justification.
- Explain the purpose of new dependencies.

## 23.5 Testing Rules

Never claim that tests pass without actually running them.

Every implementation task must include:

- Tests executed.
- Actual test results.
- Known failures.
- Remaining limitations.

Do not remove or weaken tests merely to make the suite pass.

## 23.6 Repository Safety

- Never overwrite unrelated user work.
- Inspect existing repository state before making changes.
- Do not delete files without justification.
- Do not commit credentials.
- Do not make destructive Git operations without authorization.

## 23.7 Communication

Before implementation:

- Inspect the repository.
- Identify existing code and constraints.
- Present a concise implementation plan.
- Report any important conflicts or missing decisions.

After implementation:

- Summarize changed files.
- Explain major implementation decisions.
- Report test results.
- Identify known limitations.
- Recommend the next step.

Do not report an incomplete task as completed.

## 23.8 Scope Control

The coding agent must not independently expand the project scope.

If a task requires a new architectural decision, external service, significant dependency, or change to the SPEC, document the issue and request approval.

---

# 24. Definition of Project Success

Digital Design Tutor succeeds when a student can submit a supported Digital Design problem in Persian, understand the solution step by step, inspect the generated logical structures, and distinguish between generated explanations and independently validated computational results.

The four primary quality dimensions are:

1. Computational correctness.
2. Educational quality.
3. Reproducibility.
4. Validation transparency.

**Final Engineering Principle:**

Build a reliable deterministic foundation first. Introduce the LLM only after the computational tools have clear contracts and trustworthy tests.

The goal is not to build a chatbot that talks about Digital Design. The goal is to build an educational engineering system that can solve, explain, and verify supported Digital Design problems.

