# Für einen einzelnen Omega-Agenten

Hier liegt das Plugin [`plugins/neuron_communities/`](plugins/neuron_communities/README.md) für einen eigenständigen
Omega-Agenten, z. B. einen Fork von `omega-default`. Es gibt dem Agenten sechs lesende Werkzeuge (`nc-search`,
`nc-community`, `nc-similar`, `nc-neuron`, `nc-overlap`, `nc-stats`). Sie fragen die REST-API der Schnittstelle aus
[`interface/`](../README.md) ab.

Kurz:

1. Schnittstelle installieren und starten: `communities serve`.
2. Den Ordner `plugins/neuron_communities` nach `<Omega>/plugins/` kopieren.
3. Einen Eintrag in `config/plugins-custom.yaml` und drei Einstellungen in `config/config.yaml` ergänzen.
4. Omega neu starten.

Alle Schritte, auch für Omega in Docker mit Schlüssel im Gateway, stehen im
[README des Plugins](plugins/neuron_communities/README.md).

Statt Goodfires Veröffentlichung kann der Agent auch eine **lokale Welt** lesen, das Ergebnis eines eigenen Laufs der
Pipeline. Ein Prozess der Schnittstelle stellt genau ein Release bereit; die lokale Welt bekommt also einen zweiten
(`communities --local <ordner> serve --port 8001`), und `ncApiUrl` zeigt auf ihn. Siehe
[Lokale Welt](plugins/neuron_communities/README.md#lokale-welt).

**Agenten in einem OmegaHive** nutzen nicht dieses Plugin, sondern die Hive-App und das Omega-Modul aus
[`../hive/`](../hive/README.md): dort regelt der Hive, welcher Schwarm lesen darf.

Tests: `cd interface && pytest omega/tests`. Mit `OMEGA_SRC` und `PETTA_PATH` läuft auch die MeTTa-Hälfte in PeTTa
(siehe [Tests im README des Plugins](plugins/neuron_communities/README.md#tests)).
