; omegaclaw.interp.neuron-communities: read-only access to neuron communities (Goodfire's release of
; Llama-3.1-8B, or a local world built from a pipeline run), through the hive app neuron-communities.
; Install as modules/neuron_communities/ (the import paths say so).

(Module omegaclaw.interp.neuron-communities)
(ModuleKind omegaclaw.interp.neuron-communities skill)
(ModuleVersion omegaclaw.interp.neuron-communities "0.1.0")
(ModuleEntrypoint omegaclaw.interp.neuron-communities "entry.metta")
(ModuleOptional omegaclaw.interp.neuron-communities True)
(ModuleDefaultEnabled omegaclaw.interp.neuron-communities False)
(ModuleImplementation omegaclaw.interp.neuron-communities hive-api-membrane)

(Provides omegaclaw.interp.neuron-communities (Skill nc-search))
(Provides omegaclaw.interp.neuron-communities (Skill nc-community))
(Provides omegaclaw.interp.neuron-communities (Skill nc-neuron))
(Provides omegaclaw.interp.neuron-communities (Skill nc-similar))
(Provides omegaclaw.interp.neuron-communities (Skill nc-overlap))
(Provides omegaclaw.interp.neuron-communities (Skill nc-stats))
(RuntimeDependency omegaclaw.interp.neuron-communities python ">=3.10")
(RuntimeConfig omegaclaw.interp.neuron-communities HIVE_API_URL "runtime-config")
(RuntimeConfig omegaclaw.interp.neuron-communities HIVE_WS_TOKEN "runtime-secret")

(OrganPrinciple omegaclaw.interp.neuron-communities "Read-only: answers come from the hive app neuron-communities; nothing is written and the mind contacts no other host.")

!(import! &self (car-atom (collapse (library OmegaClaw-Core ./modules/neuron_communities/src/nc_hive.py))))
!(import! &self (library OmegaClaw-Core ./modules/neuron_communities/catalog.metta))
!(import! &self (library OmegaClaw-Core ./modules/neuron_communities/affordance.metta))
!(import! &self (library OmegaClaw-Core ./modules/neuron_communities/signatures.metta))
!(import! &self (library OmegaClaw-Core ./modules/neuron_communities/skills.metta))
