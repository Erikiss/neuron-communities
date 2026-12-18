; Omega plugin "neuron_communities": read-only answers about neuron communities, taken from the
; neuron-communities interface (REST API /api/v1, folder interface/ of
; github.com/Erikiss/neuron-communities). The interface serves one release: Goodfire's 1,941
; labelled communities of Llama-3.1-8B, or a local world built from one's own pipeline run
; (nc-stats says which; ncApiUrl names the interface process).
; Setup and settings: README.md in this folder.
;
; Settings (config.yaml, environment variable OMEGA_<name> or command line name=value):
;   ncApiUrl     address of the interface, e.g. http://host.docker.internal:8000; empty (default) =
;                Omega's gateway (GATEWAY_URL + /neuron-communities) when GATEWAY_URL is set,
;                else http://127.0.0.1:8000
;   ncMaxChars   longest answer of one skill in characters, 500-20000 (default 4000)
;   ncPrompt     an (default) | aus - the short usage note in the prompt

!(import! &self (library Omega ./plugins/neuron_communities/nc_omega.py))

(= (ncApiUrl) (empty))
(= (ncMaxChars) (empty))
(= (ncPrompt) (empty))

(= (loadOmegaPlugin)
    (progn
        (configure ncApiUrl "")
        (configure ncMaxChars "4000")
        (configure ncPrompt "an")
        (add-skill
            nc-search
            "Sucht in den Neuronen-Communities der Schnittstelle (Goodfires 1941 Communities von Llama-3.1-8B oder eine lokale Welt; nur lesen). anfrage: englische Wörter und Filter, z. B. 'plural class:grammar layer:0..6 neurons:<=16', eine Community-ID wie 228121 oder ein Neuron wie L2:1857; 'seite:2' zeigt die nächsten Treffer, 'ab:13' die ab dem 14. (so nennt eine gekürzte Antwort ihre Fortsetzung); bei sort:random nennt die Fortsetzung den Seed (seed:N), mit dem die Reihenfolge beim Weiterblättern bleibt. Schichten und Neuronenzahl einer Zeile gelten für die Hauptspanne, 'gesamt' für die ganze Community."
            (anfrage))
        (add-skill
            nc-community
            "Eine Neuronen-Community im Detail: Klasse, Schichten, Neuronen, immer aktive Knoten, KL-Werte und Beispiel-Prompts. id: die Community-ID, z. B. 228121."
            (id))
        (add-skill
            nc-similar
            "Communities mit ähnlicher Beschriftung. id_oder_text: eine Community-ID (ähnlich wie diese) oder ein freier englischer Text."
            (id_oder_text))
        (add-skill
            nc-neuron
            "Alle Communities, die ein MLP-Neuron enthalten, auch außerhalb ihrer Hauptspanne ('gesamt' nennt Schichten und Neuronen der ganzen Community). neuron: z. B. L2:1857 oder L2/N1857."
            (neuron))
        (add-skill
            nc-overlap
            "Communities, die Neuronen mit dieser Community teilen (geteilte Neuronen, Jaccard, Enthaltensein). id: die Community-ID."
            (id))
        (add-skill
            nc-stats
            "Überblick: welche Veröffentlichung oder lokale Welt die Schnittstelle bereitstellt, Modell, Communities je Klasse, Gammas, Schichten, Größen und wie viel gespiegelt ist."
            ())
        (if (py-call (nc_omega.prompt_an (ncPrompt)))
            (add-prompt-extension neuron-communities (py-call (nc_omega.prompt_text)))
            ())
        (log INFO "neuron-communities-plugin" "Neuronen-Communities angebunden")
        ()))

(= (nc-search $anfrage)
    (py-call (nc_omega.search $anfrage (ncApiUrl) (ncMaxChars))))

(= (nc-community $id)
    (py-call (nc_omega.community $id (ncApiUrl) (ncMaxChars))))

(= (nc-similar $id_oder_text)
    (py-call (nc_omega.similar $id_oder_text (ncApiUrl) (ncMaxChars))))

(= (nc-neuron $neuron)
    (py-call (nc_omega.neuron $neuron (ncApiUrl) (ncMaxChars))))

(= (nc-overlap $id)
    (py-call (nc_omega.overlap $id (ncApiUrl) (ncMaxChars))))

(= (nc-stats)
    (py-call (nc_omega.stats (ncApiUrl) (ncMaxChars))))
