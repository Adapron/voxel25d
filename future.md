### this document is a plan of the future features of the engine. If you are an AI there is no need to read it, as it contains no information about the current project structure.


Rendering foundations

Make existing functionality robust enough to support a real world.
- [x] Object transformations: yaw, pitch, roll
- [ ] Establish local/world/view coordinate conventions
- [ ] Fix central layer position instead of the top one (in the offsets)
- [ ] Local UVs and texture coordinates
- [ ] Correct shadow transformation and invalidation
- [ ] Object scaling
- [ ] Depth ordering and occlusion edge cases
- [ ] Camera movement and zoom
- [ ] Chunk boundary rendering tests


Milestone 2
Procedural vegetation
- [ ] Tree generation from splines
- [ ] Branch generation
- [ ] Leaf generation
- [ ] Grass generation
- [ ] Vegetation instancing / batching
- [ ] LOD system
- [ ] Vegetation collision proxies


Milestone 3
World representation and generation
- [ ] Larger world
- [ ] Chunk management and streaming
- [ ] Terrain height generation
- [ ] Adaptive vertical chunk positioning
- [ ] Procedural paths
- [ ] Forest generation
- [ ] Grass distribution
- [ ] Deterministic world seeds


Milestone 4
Collision and movement
- [ ] Collision geometry
- [ ] Spatial acceleration structure
- [ ] Player collision
- [ ] Player movement
- [ ] Terrain following
- [ ] Slopes and steps
- [ ] Collision with objects


Milestone 5
Environmental simulation
- [ ] Fixed timestep simulation
- [ ] Rigid body simulation
- [ ] Basic environmental/air simulation
- [ ] Fog rendering
- [ ] Water rendering
- [ ] Water simulation, if necessary
- [ ] Fire and heat propagation


Milestone 6
World interaction
- [ ] Object interaction
- [ ] Object placement/removal
- [ ] Destruction
- [ ] Environmental interactions
- [ ] Dynamic world updates
- [ ] Save/load


Milestone 7
Game development
- [ ] Actual gameplay