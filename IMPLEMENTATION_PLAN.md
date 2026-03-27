# Thund Implementation Plan

## Goal

Build a new orchestration system from scratch with these constraints:

- backend is runtime-agnostic
- Modular Diffusers is the first execution runtime
- Graviton and Mellon are reference implementations only
- orchestration concerns stay separate from execution concerns

Thund should own:

- chain and step definitions
- run orchestration
- retries
- approvals
- event streaming
- artifact metadata and storage coordination
- template registry
- scheduling and worker selection

The runtime should own:

- template execution
- runtime-level validation
- progress emission
- cancellation semantics
- artifact production

## Product Shape

Thund is composed of three major parts:

1. `frontend`
   Visual chain editor, run monitoring, approvals, artifact browsing.

2. `backend`
   API, persistence, orchestration, scheduling, event streaming.

3. `runtime-modular-diffusers`
   Headless execution service for Modular Diffusers templates.

## Core Design Rules

1. The backend must not know Modular Diffusers internals.
2. The runtime must not know chain orchestration internals.
3. Step payloads must declare a runtime explicitly.
4. The frontend must consume runtime schemas, not runtime-specific hardcoded UI logic.
5. Runtime-specific metadata must be isolated behind contracts.

## Proposed Repo Layout

```text
thund/
  IMPLEMENTATION_PLAN.md
  frontend/
  backend/
    app/
      api/
      core/
      db/
      orchestration/
      runtimes/
      services/
      models/
  runtime-modular-diffusers/
    app/
      api/
      executor/
      templates/
      models/
  shared/
    contracts/
```

## Shared Domain Model

### Chain

A chain is a DAG of steps.

Each step should contain:

- `id`
- `name`
- `runtime`
- `template`
- `inputs`
- `depends_on`
- `retry_policy`
- `approval_policy`

### Run

A run is an execution instance of a chain.

Run state includes:

- run id
- chain id / version
- step states
- approval states
- artifacts
- timestamps
- event history

### Template

A template is a runtime-defined executable unit.

For Modular Diffusers that may represent:

- a known pipeline type
- a saved block graph
- a reusable runtime template

### Worker

A worker is a compute target that can serve one or more runtimes.

Worker state includes:

- worker id
- available runtimes
- capabilities
- health
- capacity
- labels / affinity info

## Runtime Contract

Backend-to-runtime contract should be narrow and stable.

### Required Runtime Operations

- `list_templates()`
- `get_template(template_name)`
- `validate_template(template_name, worker_id)`
- `get_input_schema(template_name)`
- `execute(execution_request)`
- `cancel(execution_id)`
- `get_execution(execution_id)`
- `stream_execution_events(execution_id)`

### Execution Request

```json
{
  "runtime": "modular_diffusers",
  "template": "text_to_image",
  "inputs": {
    "prompt": "a red car",
    "width": 1024,
    "height": 1024,
    "steps": 30
  },
  "worker_id": "worker-gpu-01",
  "run_id": "run_123",
  "step_id": "step_generate"
}
```

### Execution Events

Events emitted by runtimes should be normalized by the backend into a shared event model:

- `step_queued`
- `step_started`
- `step_progress`
- `step_waiting_approval`
- `step_completed`
- `step_failed`
- `artifact_created`

## Backend Architecture

### Services

- `chain_service`
- `run_service`
- `approval_service`
- `artifact_service`
- `worker_service`
- `template_service`
- `runtime_registry`
- `event_service`

### Orchestration Layer

The orchestration layer is responsible for:

- topological execution of chains
- dependency resolution
- retry behavior
- approval pauses and resume
- worker selection
- cache policy

This layer must invoke runtimes only through the runtime registry.

### Runtime Registry

The backend should maintain a runtime registry:

- `modular_diffusers -> ModularDiffusersRuntimeAdapter`

Later it can add:

- `comfyui -> ComfyRuntimeAdapter`
- `custom_runtime -> CustomRuntimeAdapter`

## Runtime: Modular Diffusers

The first runtime should be designed as a headless service, not a UI app.

### Responsibilities

- maintain a catalog of executable templates
- expose template schemas
- load model components
- execute templates
- emit progress
- surface outputs as artifacts

### Non-Goals For V1

- generic plugin marketplace
- arbitrary user Python execution
- full Mellon-style canvas authoring

### V1 Template Strategy

Do not start with arbitrary graphs.

Start with a small controlled template set:

- `text_to_image`
- `image_to_image`
- `inpaint`
- `upscale` if applicable

Each template should have:

- stable input schema
- deterministic output shape
- clear worker requirements

This keeps orchestration simple while the runtime contracts stabilize.

## Frontend Plan

The frontend can borrow ideas from Graviton but should target new APIs.

### Frontend Responsibilities

- chain editor
- step configuration forms
- run details page
- live logs / events
- approval UI
- artifact gallery

### Frontend Data Model

The frontend should render forms from backend-provided schemas:

- chain step schema
- runtime template schema
- validation responses

This avoids coupling the UI to Modular Diffusers implementation details.

## Persistence

Initial database tables:

- `chains`
- `chain_versions`
- `runs`
- `run_steps`
- `artifacts`
- `approvals`
- `workers`
- `worker_capabilities`
- `templates`
- `template_versions`
- `events`

Keep schemas generic. Avoid columns like `prompt_id`, `comfy_node_id`, or other runtime-specific fields.

## API Surface

Initial backend API:

- `POST /chains`
- `GET /chains`
- `GET /chains/{id}`
- `POST /runs`
- `GET /runs/{id}`
- `POST /runs/{id}:cancel`
- `POST /approvals/{id}:approve`
- `POST /approvals/{id}:reject`
- `GET /workers`
- `POST /workers/register`
- `GET /templates`
- `GET /templates/{runtime}/{template}`
- `GET /runs/{id}/events`

Runtime-facing API for `runtime-modular-diffusers`:

- `GET /templates`
- `GET /templates/{name}`
- `POST /executions`
- `GET /executions/{id}`
- `POST /executions/{id}:cancel`
- `GET /executions/{id}/events`

## Phased Implementation

### Phase 0: Foundation

- create repo structure
- choose backend framework
- choose frontend framework
- define shared contracts
- set up dev environment

### Phase 1: Backend Skeleton

- create backend app
- define DB schema
- create chain CRUD
- create run model
- create event model
- create worker model

Deliverable:

- backend boots
- can store chains and runs

### Phase 2: Runtime Contract

- implement runtime registry
- define runtime adapter interfaces
- define runtime execution request/result models
- stub a fake runtime for testing orchestration

Deliverable:

- backend can execute a chain against a mock runtime

### Phase 3: Modular Diffusers Runtime V1

- create headless runtime service
- add template catalog
- implement `text_to_image`
- emit normalized progress
- return artifact metadata

Deliverable:

- one step run works end to end

### Phase 4: Orchestration

- topological chain execution
- retries
- dependency resolution
- step status transitions
- run event streaming

Deliverable:

- multi-step runs execute correctly

### Phase 5: Approvals

- pause after step
- create approval record
- approve/reject action
- resume or retry step

Deliverable:

- human-in-the-loop flow works

### Phase 6: Frontend Integration

- chain editor
- runtime template picker
- step input forms from schema
- run details page
- approval UI
- event stream UI

Deliverable:

- usable vertical slice

### Phase 7: Worker Scheduling

- worker registration
- health reporting
- runtime capability sync
- worker selection policy

Deliverable:

- multiple workers supported

## Recommended Technical Order

Build in this order:

1. shared contracts
2. backend skeleton
3. mock runtime
4. orchestration against mock runtime
5. Modular Diffusers runtime
6. frontend against real backend
7. worker scheduling
8. approvals refinement

This order prevents runtime implementation details from driving the orchestration model too early.

## Immediate Next Steps

1. Create the initial repo skeleton under `thund/`.
2. Choose the backend stack.
3. Choose the frontend strategy:
   reuse Graviton frontend selectively or start fresh.
4. Define the shared contracts as actual code.
5. Implement a mock runtime before Modular Diffusers.

## Recommended Stack

Unless there is a stronger constraint, use:

- backend: FastAPI
- DB: PostgreSQL or SQLite for local development
- ORM: SQLAlchemy
- frontend: Next.js or reuse selected Graviton frontend patterns
- runtime service: Python FastAPI service
- events: SSE first, WebSocket later if needed
- task orchestration: start simple in-process, add Temporal only if proven necessary

## Strong Recommendation

Do not reintroduce Temporal, Comfy-specific registries, or overly flexible runtime graphs in V1.

The V1 objective is:

- one clean backend contract
- one runtime
- one vertical slice that proves the architecture

Everything else can be added after that foundation is stable.
