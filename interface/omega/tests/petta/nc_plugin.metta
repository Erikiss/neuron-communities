; The MeTTa half of the neuron_communities plugin in PeTTa, loaded through omega-default's own
; plugin loader (src/plugin.metta), modelled on omega-default's tests/src_plugin.metta.
; omega/tests/test_petta.py runs it from a copy of an omega-default checkout, the way
; tests/mettatest.sh runs Omega's own tests, against an interface that serves the synthetic
; release of the tests (OMEGA_ncApiUrl=<its address>).
; PeTTa's test stops at the first failing check, so the checks most likely to fail come last.

!(import! &self ./tests/lib/utils)
!(import! &self ../src/helper.py)
!(import! &self ./src/utils)
!(import! &self ../src/config.py)
!(import! &self ./src/config)
!(import! &self ../src/logger.py)
!(import! &self ./src/log)
!(import! &self ./src/skills)
!(import! &self ./src/plugin)

; as in src/loop.metta: prompt-extension is a function before any plugin adds one
(= (prompt-extension placeholder) (empty))

!(initConfig)
!(initLogger)

; Skill names are compared as text: handing a bare symbol that names a function (nc-search,
; nop, ...) to a helper that uses it inside a lambda makes PeTTa v1.0.4's specializer hang.
(= (skill-count $name)
   (let $all (getSkills)
     (size-atom (collapse (let $entry (superpose $all)
                            (if (== (repr (car-atom $entry)) $name) found (empty)))))))

(= (skill-args $name)
   (let $all (getSkills)
     (collapse (let $entry (superpose $all)
                 (let ($n $d $a) $entry
                   (if (== (repr $n) $name) $a (empty)))))))

; 1. the loader answers () (no Error)
!(test (loadPlugin (metta "neuron_communities" "./plugins/neuron_communities")) ())

; 2. getSkills lists the six skills once each, with their arguments
!(test (skill-count "nc-search") 1)
!(test (skill-count "nc-community") 1)
!(test (skill-count "nc-similar") 1)
!(test (skill-count "nc-neuron") 1)
!(test (skill-count "nc-overlap") 1)
!(test (skill-count "nc-stats") 1)
!(test (repr (skill-args "nc-search")) "((anfrage))")
!(test (repr (skill-args "nc-community")) "((id))")
!(test (repr (skill-args "nc-similar")) "((id_oder_text))")
!(test (repr (skill-args "nc-neuron")) "((neuron))")
!(test (repr (skill-args "nc-overlap")) "((id))")
!(test (repr (skill-args "nc-stats")) "(())")

; 3. the skills answer through the running interface: quoted text, a bare number and a bare
;    symbol all reach Python as the argument the model meant
!(println! (nc-stats))
!(test (contains-text (nc-stats) "release=2099-01-01-hivetest communities=4") True)
!(test (contains-text (nc-search "plural") "NC-SEARCH q=\"plural\" treffer=2") True)
!(test (contains-text (nc-community "900001") "NC-COMMUNITY 900001 | Synthetic plural noun ending") True)
!(test (contains-text (nc-community 900001) "NC-COMMUNITY 900001 | Synthetic plural noun ending") True)
!(test (contains-text (nc-neuron L2/N4786) "NC-NEURON L2:4786 communities=0") True)
!(test (contains-text (nc-neuron "layer 1 neuron 5") "NC-NEURON L1:5 communities=2") True)
!(test (contains-text (nc-similar "plural noun") "NC-SIMILAR text=\"plural noun\"") True)
!(test (contains-text (nc-overlap "900002") "NC-OVERLAP 900002 neuronen=2 nachbarn=1") True)

; 4. the usage note went into the prompt once (ncPrompt defaults to an)
!(test (size-atom (collapse (prompt-extension neuron-communities))) 1)
