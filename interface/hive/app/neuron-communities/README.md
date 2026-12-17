# Hive-App `neuron-communities`

Diese App gibt einem OmegaHive Lesezugriff auf Goodfires Neuron-Communities von Llama-3.1-8B (Programmvertrag 0.2). Sie bietet sechs Aktionen: `search`, `community`, `neuron`, `similar`, `overlap` und `stats`. Alle sind mit `"agents": true` und `"effect": "read"` erklärt. Minds bekommen ein kompaktes `detail` (Schema `nc-hive/1`), Menschen zusätzlich einen Arbeitsgraphen.

Die App liest die REST-API des Interfaces (`NEURON_COMMUNITIES_API`, Voreinstellung `http://127.0.0.1:8000`, optional mit Schlüssel `NEURON_COMMUNITIES_API_KEY`). Beide Variablen setzt man in der Umgebung des Hive-Prozesses. Optional nennt `NEURON_COMMUNITIES_SWARMS` die Schwärme, in denen die App zu Hause ist; Rechte gibt das nicht. Einbinden: `HIVE_PLUGIN_DIRS` auf diesen Ordner setzen. Freigeben: `program:neuron-communities:*` mit Modus `allow` für einen Schwarm, einen Mind oder den Hive. Nicht aktivieren: Im Install-Dialog des Hive bei „Use in“ keinen Schwarm ankreuzen. Die App hat keine Anbindungs-Hooks, und eine Aktivierung sperrt alle Minds aus (`NC-ERROR attachment_refused`). Zurücknehmen lässt sie sich bisher nur in der Datenbank des Hive (Schritt 3 der Anleitung); `DELETE …/activations/<schwarm>` reicht dafür nicht.

Die vollständige Anleitung steht in [`../../README.md`](../../README.md).
