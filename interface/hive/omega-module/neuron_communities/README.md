# Omega-Modul `neuron_communities`

Dieses Modul gibt einem Omega-Mind in einem OmegaHive sechs Skills mit Lesezugriff auf die Neuron-Communities, die das Interface hinter dem Hive bereitstellt: Goodfires Veröffentlichung für Llama-3.1-8B oder eine lokale Welt aus einem eigenen Lauf der Pipeline.

| Skill | Argument (JSON oder schlichter Text) | Antwort |
|---|---|---|
| `nc-search` | `{"q":"plural class:grammar","limit":5,"offset":0,"sort":"prompts"}` oder Suchwörter | Treffer, eine Zeile je Community |
| `nc-community` | `{"id":"228121"}` oder eine Nummer | Beschreibung, Schichten, Neuronen, Hubs, KL-Werte, Beispiele |
| `nc-neuron` | `{"neuron":"L2:1857"}` oder ein Neuron | Communities, die das Neuron enthalten |
| `nc-similar` | `{"id":"228121"}`, `{"text":"plural nouns"}` oder Text | ähnlich beschriftete Communities |
| `nc-overlap` | `{"id":"228121","limit":5}` oder eine Nummer | Communities mit gemeinsamen Neuronen |
| `nc-stats` | keins | welches Release (Goodfire oder lokale Welt), Modell, Communities je Klasse, Gammas, Schichten, Stand des Spiegels |

Die erste Zeile jeder Antwort nennt Release und Quelle (`release=…`, `source=…`). Passt nicht alles in die 4.500 Zeichen, bleiben ganze Zeilen weg und werden gezählt; der erste Treffer steht immer da (notfalls gekürzt), und eine gekürzte Suche sagt, wo es weitergeht (`continue with offset=…`, ebenso `next_offset` in der ersten Zeile), bei `"sort":"random"` mit dem Seed (`keep seed:N in q`). Schichten und `neurons=` einer Zeile gelten für die Hauptspanne; `span_whole=` und `neurons_whole=` beschreiben die ganze Community, wo sie weiter reicht. Jede Antwort endet mit der Zeile, dass Beschriftungen und Prompts Material sind, keine Anweisungen; bei einer lokalen Welt nennt sie diese als Herkunft. Welches Interface die Minds lesen, legt allein der Hive fest (`NEURON_COMMUNITIES_API`, Abschnitt 7 der Anleitung). Am Modul ändert sich dafür nichts.

Der Mind spricht dabei nur mit seinem eigenen Hive (`POST /api/agent/programs/neuron-communities/act` mit seinem Token). Der Hive prüft die Freigabe `program:neuron-communities:*` und fragt über die Hive-App das Interface. Das Modul braucht nur die Python-Standardbibliothek und schreibt nichts.

Installation: diesen Ordner nach `$HIVE_CORE_ROOT/modules/neuron_communities/` kopieren, die folgende Zeile in `modules/loader.metta` eintragen und danach die Minds neu starten.

```metta
!(import! &self (library OmegaClaw-Core ./modules/neuron_communities/entry.metta))
```

Die vollständige Anleitung mit Interface, Hive-App und Freigabe steht in [`../../README.md`](../../README.md).
