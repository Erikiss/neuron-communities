// Interface texts in German and English.  The language comes from the last visit (localStorage)
// or the browser (navigator.language); the toggle in the header switches it.
//
// An entry is [german, english]; a text that depends on a number is [[one, other], [one, other]]
// and is chosen by vars.n (or vars.count), which must be the raw number: Intl.PluralRules picks
// the form, so a formatted "1.000" never counts as one.  {name} placeholders are filled from
// vars; numbers are formatted for the language.

const STORAGE = 'nc.lang';

let lang = initial();

function initial() {
  try {
    const stored = localStorage.getItem(STORAGE);
    if (stored === 'de' || stored === 'en') return stored;
  } catch {
    /* storage unavailable */
  }
  return String(navigator.language || 'en').toLowerCase().startsWith('de') ? 'de' : 'en';
}

export function getLang() {
  return lang;
}

export function setLang(next) {
  lang = next === 'de' ? 'de' : 'en';
  try {
    localStorage.setItem(STORAGE, lang);
  } catch {
    /* this page only */
  }
  document.documentElement.lang = lang;
}

const S = {
  // ---------------------------------------------------------------- shell
  skip: ['Zum Inhalt springen', 'Skip to content'],
  'brand.name': ['Neuron Communities', 'Neuron Communities'],
  'brand.tag': ['inoffiziell', 'unofficial'],
  'brand.home': ['zur Übersicht', 'to the overview'],
  'doc.title': ['Neuron Communities · inoffizielle Oberfläche', 'Neuron Communities · unofficial interface'],
  'boot.loading': ['Lade Release-Informationen …', 'Loading release information…'],
  'nav.label': ['Werkzeuge', 'Tools'],
  'nav.api': ['API-Doku', 'API docs'],
  'nav.apiTip': ['REST-API mit OpenAPI-Dokumentation', 'REST API with OpenAPI documentation'],
  'nav.llmsTip': ['Anleitung für Sprachmodelle (Klartext)', 'Plain-text guide for language models'],
  'nav.openapiTip': ['Beschreibung der REST-API (OpenAPI, JSON)', 'Description of the REST API (OpenAPI, JSON)'],
  'nav.glossary': ['Begriffe', 'Glossary'],
  'nav.glossaryTip': ['Was die Begriffe bedeuten', 'What the terms mean'],
  'lang.label': ['Sprache', 'Language'],
  'theme.label': ['Farbschema', 'Colour scheme'],
  'theme.auto': ['wie das System', 'as the system'],
  'theme.light': ['hell', 'light'],
  'theme.dark': ['dunkel', 'dark'],
  'theme.now': ['Farbschema: {mode}', 'Colour scheme: {mode}'],
  'sub.text': ['Inoffizielle Such-Oberfläche für die {n} Neuron-Communities von {model}.', 'Unofficial search interface for the {n} neuron communities of {model}.'],
  'sub.data': ['Daten:', 'Data:'],
  'sub.explorer': ['Goodfire-Explorer', 'Goodfire explorer'],
  'sub.research': ['Forschungsbeitrag', 'research post'],
  'foot.attribution': ['Daten: Goodfire AI · Neuron-Communities von Llama-3.1-8B · inoffizielle Oberfläche', 'Data: Goodfire AI · Neuron communities of Llama-3.1-8B · unofficial interface'],
  'foot.release': ['Release', 'Release'],
  'foot.mcpTip': ['MCP-Server für Sprachmodelle unter /mcp', 'MCP server for language models at /mcp'],
  // while the release is not known (still loading, or the request failed): no source named
  'sub.textGeometry': ['Inoffizielle Such-Oberfläche für die {n} Neuron-Communities eines Modells mit {layers} Layern × {d} MLP-Neuronen.', 'Unofficial search interface for the {n} neuron communities of a model with {layers} layers × {d} MLP neurons.'],
  'sub.textNoModel': ['Inoffizielle Such-Oberfläche für {n} Neuron-Communities.', 'Unofficial search interface for {n} neuron communities.'],
  'sub.neutral': ['Inoffizielle Such-Oberfläche für Neuron-Communities.', 'Unofficial search interface for neuron communities.'],
  'foot.attributionNeutral': ['Neuron-Communities · inoffizielle Oberfläche', 'Neuron communities · unofficial interface'],
  // a local release (`communities local build`, served with --local / NC_LOCAL_RELEASE)
  'model.geometry': ['{layers} Layer × {d} MLP-Neuronen', '{layers} layers × {d} MLP neurons'],
  'sub.local': ['Lokale Welt {name}', 'Local world {name}'],
  'sub.built': ['gebaut {date}', 'built {date}'],
  'sub.caps': ['Zahlen gedeckelt (ASSIGN_CAP)', 'counts capped (ASSIGN_CAP)'],
  'sub.tokenIds': ['Prompts als Token-IDs', 'prompts as token ids'],
  'local.tokenIds': ['Diese lokale Welt wurde ohne Tokenizer gebaut: Prompt-Texte zeigen Token-IDs ⟨id⟩, das Anfangs-Token (begin of text) eingeschlossen. Mit --tokenizer gebaut, zeigt sie Text.', 'This local world was built without a tokenizer: prompt texts show token ids ⟨id⟩, the begin-of-text token included. Built with --tokenizer, it shows text.'],
  'caps.run': ['Dieser Lauf testete höchstens {cap} Prompts je Community mit bis zu 64 Neuronen; {k} der {n} Kandidaten-Communities erreichten ihre Grenze.', 'This run tested at most {cap} prompts per community of up to 64 neurons; {k} of the {n} communities of the dictionary reached their cap.'],
  'foot.attributionLocal': ['Daten: Lokale Welt {name} · aus einem Pipeline-Lauf gebaut · inoffizielle Oberfläche', 'Data: Local world {name} · built from a pipeline run · unofficial interface'],
  'doc.titleLocal': ['Neuron Communities · lokale Welt {name}', 'Neuron Communities · local world {name}'],
  'glossary.title': ['Begriffe', 'Glossary'],
  'glossary.intro': ['Nach der Methode des Forschungsbeitrags und den Beschriftungen des Explorers.', "Written from the research post's method and the explorer's captions."],

  // ---------------------------------------------------------------- API key
  'key.title': ['API-Schlüssel', 'API key'],
  'key.text': ['Dieser Server verlangt einen API-Schlüssel. Er wird nur in diesem Browser gespeichert und bei jeder Anfrage als Header X-API-Key gesendet.', 'This server asks for an API key. It is stored in this browser only and sent with every request as the X-API-Key header.'],
  'key.label': ['Schlüssel', 'Key'],
  'key.save': ['Speichern', 'Save'],
  'key.saved': ['API-Schlüssel gespeichert.', 'API key saved.'],
  'key.cleared': ['API-Schlüssel entfernt.', 'API key removed.'],
  'key.stored': ['API-Schlüssel gespeichert:', 'API key stored:'],
  'key.storedLong': ['In diesem Browser ist ein API-Schlüssel gespeichert; jede Anfrage sendet ihn als X-API-Key.', 'An API key is stored in this browser; every request sends it as X-API-Key.'],
  'key.change': ['ändern', 'change'],
  'key.clear': ['entfernen', 'remove'],
  'key.enter': ['API-Schlüssel eingeben', 'Enter an API key'],
  'key.manage': ['API-Schlüssel verwalten', 'Manage the API key'],

  // ---------------------------------------------------------------- widgets
  close: ['Schließen', 'Close'],
  cancel: ['Abbrechen', 'Cancel'],
  ok: ['OK', 'OK'],
  copied: ['Kopiert', 'Copied'],
  'copy.failed': ['Kopieren fehlgeschlagen', 'Copying failed'],
  'copy.manualTitle': ['Zum Kopieren markiert', 'Selected for copying'],
  'copy.manualHint': ['Der Browser erlaubt kein automatisches Kopieren. Strg+C bzw. ⌘C kopiert den markierten Text.', 'The browser does not allow copying automatically. Ctrl+C or ⌘C copies the selected text.'],
  retry: ['Erneut versuchen', 'Try again'],
  'error.generic': ['Anfrage fehlgeschlagen', 'Request failed'],
  'error.badRequest': ['Ungültige Anfrage', 'Invalid request'],
  'error.unauthorized': ['API-Schlüssel fehlt oder ist falsch', 'API key missing or wrong'],
  'error.forbidden': ['Nicht erlaubt', 'Not allowed'],
  'error.notFound': ['Nicht gefunden', 'Not found'],
  'error.conflict': ['Nicht verfügbar', 'Not available'],
  'error.rateLimited': ['Zu viele Anfragen', 'Too many requests'],
  'error.upstream': ['Datenquelle nicht erreichbar', 'Data source unreachable'],
  'error.network': ['Server nicht erreichbar', 'Server unreachable'],
  'error.retryAfter': ['Erneut versuchen in {s} s.', 'Try again in {s} s.'],

  // ---------------------------------------------------------------- units
  'unit.communities': [['Community', 'Communities'], ['community', 'communities']],
  'unit.neurons': [['Neuron', 'Neuronen'], ['neuron', 'neurons']],
  'unit.layers': [['Layer', 'Layer'], ['layer', 'layers']],
  'unit.prompts': [['Prompt', 'Prompts'], ['prompt', 'prompts']],

  // ---------------------------------------------------------------- classes (ids of the release)
  'class.grammar': ['Grammatik', 'Grammar'],
  'class.retrieval': ['Abruf und Berechnung', 'Retrieval and computation'],
  'class.topic': ['Thema', 'Topic'],
  'class.formatting': ['Formatierung', 'Formatting'],
  'class.lexical': ['Gängige Phrasen', 'Common phrases'],
  'class.calibration': ['Token-Unterdrückung', 'Token suppression'],
  'class.subword': ['Wortteile', 'Subword'],
  'class.other': ['Sonstige', 'Other'],
  'class.unlabelled': ['Ohne Label', 'Unlabelled'],

  // ---------------------------------------------------------------- search
  'search.title': ['Communities durchsuchen', 'Search the communities'],
  'search.kpiPrompts': ['zurückgehaltene Prompts erklärt', 'held-out prompts explained'],
  'search.kpiPromptsLocal': ['Prompts der Welt erklärt', 'prompts of the world explained'],
  'search.placeholderEx': ['Suchen, z. B. {ex} …', 'Search, e.g. {ex}…'],
  'search.kpiGammas': ['Auflösungen', 'resolutions'],
  'search.kpiModel': ['Modell', 'model'],
  'search.label': ['Suchtext oder Filter', 'Search text or filters'],
  'search.placeholder': ['Suchen, z. B. plural, class:grammar, L2:1857 …', 'Search, e.g. plural, class:grammar, L2:1857…'],
  'search.submit': ['Suchen', 'Search'],
  'search.hint': ['Beispiele:', 'Examples:'],
  'search.loading': ['Suche läuft …', 'Searching…'],
  'search.forQuery': ['für', 'for'],
  'search.withFilters': ['(gefiltert)', '(filtered)'],
  'search.openNeuron': ['Alle Communities mit Neuron {ref} ansehen', 'See all communities with neuron {ref}'],
  'search.emptyTitle': ['Keine Community gefunden', 'No community found'],
  'search.emptyFilters': ['– die Filter schränken die Liste ein.', '– the filters narrow the list.'],
  'search.emptyWords': ['Weniger oder andere Wörter versuchen; die Labels sind englisch.', 'Try fewer or other words; the labels are in English.'],
  'search.emptyTry': ['Zum Beispiel:', 'For example:'],
  'search.more': ['{n} weitere laden ({shown} von {total} angezeigt)', 'Load {n} more ({shown} of {total} shown)'],
  'search.allShown': ['Alle {n} angezeigt.', 'All {n} shown.'],

  'help.button': ['Hilfe zur Suchsyntax', 'Search syntax help'],
  'help.title': ['Suchsyntax', 'Search syntax'],
  'help.intro': ['Wörter, Phrasen und Filter lassen sich kombinieren. Ein Klick auf ein Beispiel startet die Suche.', 'Combine words, phrases and filters. Click an example to run it.'],
  'help.operators': ['Operatoren', 'Operators'],
  'help.more': ['Alle Filter und Sortierungen:', 'All filters and sort orders:'],
  'ex.words': ['Wortsuche, gerankt (Name, Beschreibung, Taxonomie)', 'word search, ranked (name, description, taxonomy)'],
  'ex.phrase': ['genaue Phrase aus ganzen Wörtern', 'exact phrase of whole words'],
  'ex.class': ['nur eine Klasse (ID oder Name)', 'one class only (id or name)'],
  'ex.gamma': ['Leiden-Auflösung γ', 'Leiden resolution γ'],
  'ex.gammaLocal': ['Auflösung γ, bei der die Community gefunden wurde', 'resolution γ at which the community was found'],
  'ex.unlabelled': ['nur Communities ohne Label', 'only communities without a label'],
  'ex.sortGamma': ['nach Auflösung γ sortiert, kleinste zuerst', 'sorted by resolution γ, smallest first'],
  'ex.layerLocal': ['Hauptbereich überlappt Layer {from} bis {to}', 'main span overlaps layers {from} to {to}'],
  'ex.neuronLocal': ['Communities mit diesem Neuron', 'communities that contain this neuron'],
  'ex.inPromptsLocal': ['zusätzlich zu den Labels auch die Prompt-Texte durchsuchen', 'search the prompt texts as well as the labels'],
  'ex.neurons': ['höchstens 16 Neuronen im Hauptbereich', 'at most 16 neurons in the main span'],
  'ex.layer': ['Hauptbereich überlappt Layer 10 bis 14', 'main span overlaps layers 10 to 14'],
  'ex.neuron': ['Communities mit diesem Neuron (gespiegelte Details)', 'communities that contain this neuron (mirrored details)'],
  'ex.id': ['eine Community direkt öffnen (mit Enter)', 'open one community directly (with Enter)'],
  'ex.nec': ['Median-KL der Notwendigkeit mindestens 1,5', 'median necessity KL at least 1.5'],
  'ex.curated': ['nur handkuratierte Themen-Communities', 'only hand-curated topic communities'],
  'ex.hasDetail': ['Detaildatei liegt im lokalen Spiegel', 'detail file is in the local mirror'],
  'ex.inPrompts': ['zusätzlich zu den Labels auch die Prompt-Texte durchsuchen (gespiegelte Details)', 'search the prompt texts as well as the labels (mirrored details)'],
  'ex.not': ['muss „plural“ enthalten, nicht „verb“', 'must contain "plural", not "verb"'],
  'ex.notClass': ['alle Klassen außer einer (ID oder Name)', 'every class but one (id or name)'],
  'ex.or': ['Präfix und ODER (Operatoren großgeschrieben)', 'prefix and OR (operators in capitals)'],
  'ex.sort': ['Filter und Sortierung kombiniert', 'a filter and a sort order combined'],
  'field.name': ['Name', 'name'],
  'field.description': ['Beschreibung', 'description'],
  'field.taxonomy': ['Taxonomie', 'taxonomy'],
  'field.class': ['Klasse', 'class'],
  'field.example': ['Beispiel', 'example'],
  'field.prompts': ['Prompts', 'prompts'],
  'field.id': ['ID', 'id'],
  'field.neurons': ['Neuronen', 'neurons'],

  'filters.title': ['Filter', 'Filters'],
  'filters.toggle': ['Filter', 'Filters'],
  'filters.toggleN': ['Filter ({n})', 'Filters ({n})'],
  'filters.reset': ['Zurücksetzen', 'Reset'],
  'filters.class': ['Verhaltensklasse', 'Behaviour class'],
  'filters.allClasses': ['Alle Klassen', 'All classes'],
  'filters.gamma': ['Auflösung γ', 'Resolution γ'],
  'filters.gammaHelp': ['Leiden-Auflösung: höheres γ, kleinere Communities.', 'Leiden resolution: higher γ, smaller communities.'],
  'filters.size': ['Höchstens Neuronen', 'Max neurons'],
  'filters.sizeHelp': ['im Hauptbereich', 'in the main span'],
  'filters.layers': ['Mindestens Layer', 'Min layers'],
  'filters.layersHelp': ['Layer mit Neuronen im Hauptbereich', 'layers with neurons in the main span'],
  'filters.any': ['alle', 'any'],
  'filters.more': ['Weitere', 'More'],
  'filters.curated': ['nur kuratierte', 'curated only'],
  'filters.mirrored': ['nur gespiegelte (Details lokal)', 'mirrored only (details local)'],

  'sort.label': ['Sortierung', 'Sort'],
  'sort.relevance': ['Relevanz', 'Relevance'],
  'sort.prompts': ['Erklärte Prompts', 'Prompts explained'],
  'sort.neurons': ['Neuronen', 'Neurons'],
  'sort.layers': ['Layer', 'Layers'],
  'sort.nec': ['Notwendigkeit (Median-KL)', 'Necessity (median KL)'],
  'sort.suff': ['Hinreichend (Median-KL)', 'Sufficiency (median KL)'],
  'sort.name': ['Name', 'Name'],
  'sort.gamma': ['Auflösung γ', 'Resolution γ'],
  'sort.direction': ['Richtung', 'Direction'],
  'sort.desc': ['absteigend, größte zuerst', 'descending, largest first'],
  'sort.asc': ['aufsteigend, kleinste zuerst', 'ascending, smallest first'],
  'sort.az': ['A–Z', 'A–Z'],
  'sort.za': ['Z–A', 'Z–A'],

  'card.curated': ['kuratiert', 'curated'],
  'card.curatedTip': ['Handkuratierte Themen-Community', 'Hand-curated topic community'],
  'card.mirrored': ['gespiegelt', 'mirrored'],
  'card.mirroredTip': ['Die Detaildatei liegt im lokalen Spiegel.', 'The detail file is in the local mirror.'],
  'card.gammaTip': ['Leiden-Auflösung γ, bei der die Community gefunden wurde', 'Leiden resolution γ at which the community was found'],
  'card.foundIn': ['Treffer in:', 'Found in:'],
  'card.nec': ['notw.', 'nec'],
  'card.suff': ['hinr.', 'suff'],
  'card.klTip': ['Median-KL: Notwendigkeit (hoch = die Community wird gebraucht) und Hinreichend (niedrig = die Community genügt allein)', 'Median KL: necessity (high = the community is needed) and sufficiency (low = the community alone suffices)'],
  'card.ablated': ['ohne Community:', 'community ablated:'],
  'card.clean': ['normal:', 'clean:'],
  'prompt.eod': ['Ende des Dokuments', 'end of document'],
  'strip.aria': ['Layer mit Neuronen: {layers}; Bereich {span}', 'Layers with neurons: {layers}; span {span}'],
  'strip.ariaMain': ['Layer mit Neuronen des Hauptbereichs: {layers}; Bereich {span}', 'Layers with neurons of the main span: {layers}; span {span}'],

  // ---------------------------------------------------------------- charts
  'chart.explore': ['{title}: mit den Pfeiltasten erkunden', '{title}: explore with the arrow keys'],
  'chart.table': ['Als Tabelle', 'As a table'],
  'hist.aria': ['Histogramm {title}: Median-KL {median}, n = {n}, {share} mit KL {op} {tau}', 'Histogram {title}: median KL {median}, n = {n}, {share} with KL {op} {tau}'],
  'hist.axis': ['KL (log)', 'KL (log)'],
  'hist.median': ['Median', 'median'],
  'hist.passes': ['besteht', 'passes'],
  'hist.fails': ['besteht nicht', 'fails'],
  'hist.colRange': ['KL-Bereich', 'KL range'],
  'hist.colShare': ['Anteil', 'Share'],
  'hist.colVerdict': ['Test', 'Test'],
  'hist.passBins': ['besteht den Test', 'passes the test'],
  'hist.failBins': ['besteht nicht', 'fails'],
  'hist.refLine': ['Schwelle τ', 'threshold τ'],
  'cov.intro': ['Für jeden zusammenhängenden Teilbereich der Layer der Community: wie viele Prompts sie erklärt, wenn sie darauf beschränkt wird. Zeilen: erster Layer, Spalten: letzter Layer; gestrichelt umrandet ist der Hauptbereich. Ein Klick wählt einen Bereich.', "For every contiguous run of the community's layers: how many prompts the community explains when restricted to it. Rows: first layer, columns: last layer; the dashed outline marks the main span. Click a cell to select a span."],
  'cov.axisFirst': ['erster Layer des Bereichs', 'first layer of the span'],
  'cov.axisLast': ['letzter Layer des Bereichs', 'last layer of the span'],
  'cov.aria': ['Heatmap der Teilbereiche über {n} Layer, höchstens {max} Prompts; Hauptbereich {main}', 'Heat map of the sub-spans over {n} layers, at most {max} prompts; main span {main}'],
  'cov.explore': ['Heatmap: Pfeiltasten bewegen, Enter wählt den Bereich', 'Heat map: arrow keys move, Enter selects the span'],
  'cov.notEvaluated': ['nicht ausgewertet', 'not evaluated'],
  'cov.ofTested': ['von {n} getesteten', 'of {n} tested'],
  'cov.main': ['Hauptbereich', 'main span'],
  'cov.mainLong': ['Der Hauptbereich: dieser Teilbereich erklärt die meisten Prompts.', 'The main span: this sub-span explains the most prompts.'],
  'cov.mainLegend': ['Hauptbereich', 'main span'],
  'cov.selected': ['gewählter Bereich', 'selected span'],
  'cov.passAll': ['Prompts bestehen alle drei Tests', 'prompts pass all three tests'],
  'cov.backToMain': ['Zurück zum Hauptbereich', 'Back to the main span'],
  'cov.scale': ['Prompts, wenige → viele', 'prompts, few → many'],
  'cov.colSpan': ['Bereich', 'Span'],
  'cov.colLayers': ['Layer', 'Layers'],
  'cov.colPrompts': ['Prompts', 'Prompts'],
  'cov.colTested': ['getestet', 'tested'],
  'cov.none': ['Keine Auswertung der Teilbereiche in dieser Detaildatei.', 'No sub-span evaluation in this detail file.'],
  'cov.pick': ['Auflösung der Heatmap', 'Resolution of the heat map'],

  // ---------------------------------------------------------------- community page
  'c.loading': ['Lade …', 'Loading…'],
  'c.back': ['Alle Communities', 'All communities'],
  'c.breadcrumb': ['Navigation', 'Navigation'],
  'c.onThisPage': ['Auf dieser Seite:', 'On this page:'],
  'c.stats': ['Kennzahlen', 'Key figures'],
  'c.tests': ['Kausale Tests', 'Causal tests'],
  'c.neurons': ['Neuronen nach Layer', 'Neurons by layer'],
  'c.coverage': ['Teilbereiche', 'Sub-span coverage'],
  'c.family': ['Familie', 'Family'],
  'c.prompts': ['Prompts', 'Prompts'],
  'c.example': ['Beispiel', 'Example'],
  'c.similar': ['Ähnliche Communities', 'Similar communities'],
  'c.similarIntro': ['Nach Label und Beschreibung (Textähnlichkeit), nicht nach Neuronen.', 'By label and description (text similarity), not by neurons.'],
  'c.similarNone': ['Keine ähnlichen Communities gefunden.', 'No similar communities found.'],
  'c.similarTip': ['Textähnlichkeit (Kosinus, 0 bis 1)', 'Text similarity (cosine, 0 to 1)'],
  'c.similarity': ['Ähnlichkeit', 'similarity'],
  'c.overlap': ['Überlappende Communities', 'Overlapping communities'],
  'c.overlapIntro': ['Communities mit gemeinsamen Neuronen, gezählt über alle Neuronen beider, nicht nur über ihre Hauptbereiche; Containment 1,0 heißt: die kleinere liegt ganz in der größeren.', 'Communities that share neurons, counted over all neurons of both, not only those of their main spans; containment 1.0 means the smaller one lies entirely inside the larger.'],
  'c.overlapNone': ['Keine andere gespiegelte Community teilt Neuronen mit dieser.', 'No other mirrored community shares neurons with this one.'],
  'c.overlapNeedsDetail': ['Überlappungen brauchen die Detaildatei', 'Overlaps need the detail file'],
  'c.shared': [['{n} gemeinsames Neuron', '{n} gemeinsame Neuronen'], ['{n} shared neuron', '{n} shared neurons']],
  'c.containment': ['Containment', 'containment'],
  'c.neuronsIntro': ['{n} Neuronen in {layers} Layern ({span}). Hervorgehoben sind die Layer des Hauptbereichs. Ein Klick auf ein Neuron zeigt alle Communities, die es enthalten.', '{n} neurons in {layers} layers ({span}). The layers of the main span are highlighted. Click a neuron to see every community that contains it.'],
  'c.mainSpanLayer': ['Layer des Hauptbereichs', 'main-span layer'],
  'c.otherLayer': ['übrige Layer', 'other layers'],
  'c.hubs': ['Always-on-Hubs in diesen Layern', 'Always-on hubs in these layers'],
  'c.hubsIntro': [
    ['{n} Neuron, das für fast jeden Prompt wichtig ist: aus jeder Community entfernt und in jedem Hinreichend-Test erhalten.', '{n} Neuronen, die für fast jeden Prompt wichtig sind: aus jeder Community entfernt und in jedem Hinreichend-Test erhalten.'],
    ['{n} neuron that matters for almost every prompt: removed from every community and kept in every sufficiency test.', '{n} neurons that matter for almost every prompt: removed from every community and kept in every sufficiency test.'],
  ],
  'c.noHubs': ['Keine Always-on-Hubs in diesen Layern.', 'No always-on hubs in these layers.'],
  'c.unknown': ['Unbekannte Community', 'Unknown community'],
  'c.unlabelledName': ['Community {id} ohne Label', 'unlabelled community {id}'],
  'c.similarNoLabel': ['Diese Community hat kein Label: Es gibt keinen Text, mit dem sich andere vergleichen ließen.', 'This community has no label: there is no text to compare others with.'],
  'c.overlapNoneLocal': ['Keine andere Community teilt Neuronen mit dieser.', 'No other community shares neurons with this one.'],
  'c.overlapNonePartialLocal': ['Keine andere Community, deren Detaildatei sich in diesem lokalen Release lesen lässt, teilt Neuronen mit dieser.', 'No other community whose detail file can be read in this local release shares neurons with this one.'],
  'c.noDetailLocal': ['Keine lesbare Detaildatei in der lokalen Welt', 'No readable detail file in the local world'],
  'c.noDetailLocalText': ['Der Index der lokalen Welt führt diese Community, ihr Verzeichnis enthält aber keine lesbare Detaildatei für sie. Gezeigt wird der Indexeintrag. Abhilfe: die Welt neu bauen (communities local build … --force) und danach den Server neu starten.', "The local world's index lists this community, but its directory holds no readable detail file for it. Shown is the index entry. To fix it, build the world again (communities local build … --force), then restart the server."],
  'c.noDetail': ['Detaildatei nicht verfügbar', 'Detail file not available'],
  'c.noDetailText': ['Gezeigt wird der Indexeintrag. Tests, Neuronen, Teilbereiche und Prompts stehen in der Detaildatei, die dieser Server gerade nicht lesen kann:', 'Showing the index entry. Tests, neurons, sub-spans and prompts live in the detail file, which this server cannot read now:'],
  'c.noDetailRelease': ['Keine Detaildatei im Release', 'No detail file in the release'],
  'c.noDetailReleaseText': ['Goodfires Release führt diese Community im Index, veröffentlicht aber keine Detaildatei für sie. Gezeigt wird der Indexeintrag; Tests, Neuronen, Teilbereiche und Prompts gibt es für sie nicht.', "Goodfire's release lists this community in its index but publishes no detail file for it. Shown is the index entry; there are no tests, neurons, sub-spans or prompts for it."],
  'c.notMirroredOffline': ['Die Detaildatei liegt nicht im lokalen Spiegel, und dieser Server ist offline (NC_OFFLINE=1): er lädt nichts herunter.', 'The detail file is not in the local mirror, and this server is offline (NC_OFFLINE=1): it downloads nothing.'],
  'c.notMirroredNoFetch': ['Die Detaildatei liegt nicht im lokalen Spiegel, und dieser Server lädt Detaildateien nicht beim Öffnen nach (NC_ALLOW_REMOTE_FETCH=0).', 'The detail file is not in the local mirror, and this server does not download detail files when they are opened (NC_ALLOW_REMOTE_FETCH=0).'],
  'c.notMirroredReadOnly': ['Die Detaildatei liegt nicht im lokalen Spiegel, und das Datenverzeichnis dieses Servers ist schreibgeschützt: Er lädt nichts nach, weil er nichts Geladenes ablegen könnte.', "The detail file is not in the local mirror, and this server's data directory is read-only: nothing it downloaded could be kept, so it downloads nothing."],
  'c.notMirrored': ['Die Detaildatei liegt nicht im lokalen Spiegel, und dieser Server lädt sie gerade nicht nach.', 'The detail file is not in the local mirror, and this server does not download it now.'],
  'c.mirrorAbsent': ['Das Release enthält keine Detaildatei für diese Community; es gibt nichts zu spiegeln.', 'The release has no detail file for this community; there is nothing to mirror.'],
  'c.overlapNoDetail': ['Ohne die Detaildatei dieser Community sind ihre Neuronen unbekannt.', "Without this community's detail file its neurons are unknown."],
  'c.mirrorThis': ['Diese Community spiegeln', 'Mirror this community'],
  'c.mirroring': ['Wird gespiegelt …', 'Mirroring…'],
  'c.mirrored': ['Gespiegelt – die Details werden geladen.', 'Mirrored – loading the details.'],
  'tile.neurons': ['Neuronen', 'Neurons'],
  'tile.neuronsTip': ['Neuronen im Hauptbereich, dem Teilbereich, der die meisten Prompts erklärt', 'Neurons in the main span, the sub-span that explains the most prompts'],
  'tile.ofTotal': ['von {n} insgesamt', 'of {n} in total'],
  'tile.mainSpan': ['im Hauptbereich', 'in the main span'],
  'tile.layers': ['Layer', 'Layers'],
  'tile.prompts': ['Erklärte Prompts', 'Prompts explained'],
  'tile.promptsTip': ['Zurückgehaltene Prompts, auf denen die Community im Hauptbereich alle drei Tests besteht', 'Held-out prompts on which the community passes all three tests on its main span'],
  'tile.promptsTipLocal': ['Prompts der Welt, auf denen die Community im Hauptbereich alle drei Tests besteht. Zahlen einer lokalen Welt sind durch ASSIGN_CAP gedeckelt, Goodfires nicht: nicht vergleichbar.', "Prompts of the world on which the community passes all three tests on its main span. Counts of a local world are capped by ASSIGN_CAP, Goodfire's are not: not comparable."],
  'tile.ofTested': ['von {n} getesteten ({pct})', 'of {n} tested ({pct})'],
  'tile.nec': ['Median-KL notwendig', 'Median KL necessity'],
  'tile.necSub': ['besteht ab KL ≥ {tau}', 'passes at KL ≥ {tau}'],
  'tile.necTip': ['KL(sauber ‖ Community auf null): wie stark sich die Vorhersage ohne die Community ändert', 'KL(clean ‖ community zero-ablated): how much the prediction changes without the community'],
  'tile.suff': ['Median-KL hinreichend', 'Median KL sufficiency'],
  'tile.suffSub': ['besteht bis KL ≤ {tau}', 'passes at KL ≤ {tau}'],
  'tile.suffTip': ['KL(sauber ‖ nur die Community): wie gut die Community allein die Vorhersage erhält', 'KL(clean ‖ only the community): how well the community alone keeps the prediction'],
  'stats.measure': ['Kennzahl', 'Measure'],
  'stats.main': ['Hauptbereich', 'Main span'],
  'stats.whole': ['Ganze Community', 'Whole community'],
  'stats.neurons': ['Neuronen', 'Neurons'],
  'stats.layers': ['Layer mit Neuronen', 'Layers with neurons'],
  'stats.prompts': ['Erklärte Prompts', 'Prompts explained'],
  'stats.necessary': ['Notwendig auf (Prompts)', 'Necessary on (prompts)'],
  'stats.ofTested': ['{n} von {total}', '{n} of {total}'],
  'stats.medNec': ['Median-KL ohne Community (notwendig)', 'Median KL ablated (necessity)'],
  'stats.medSuff': ['Median-KL nur Community (hinreichend)', 'Median KL community only (sufficiency)'],
  'stats.foot': ['Schwellen: notwendig bei KL ≥ {tauN}, hinreichend bei KL ≤ {tauS}.', 'Thresholds: necessary at KL ≥ {tauN}, sufficient at KL ≤ {tauS}.'],
  'stats.spans': [['{n} Teilbereich ausgewertet.', '{n} Teilbereiche ausgewertet.'], ['{n} sub-span evaluated.', '{n} sub-spans evaluated.']],
  'tax.title': ['Taxonomie', 'Taxonomy'],
  'tax.level1': ['Ebene 1', 'level 1'],
  'tax.primary': ['primär', 'primary'],
  'tax.secondary': ['sekundär', 'secondary'],
  'tax.function': ['Funktion', 'function'],
  'test.intro': ['KL(sauber ‖ Eingriff) auf den {n} von {tested} getesteten Prompts, auf denen die Community im Hauptbereich notwendig ist (KL ≥ {tau}). Gemeinsame x-Achse, logarithmisch.', 'KL(clean ‖ intervened) on the {n} of {tested} tested prompts on which the community is necessary on its main span (KL ≥ {tau}). Shared x axis, log scale.'],
  'test.nec': ['Notwendigkeit', 'Necessity'],
  'test.suff': ['Hinreichend', 'Sufficiency'],
  'test.layer': ['Layer notwendig (nur Hubs)', 'Layer necessity (hubs only)'],
  'test.necCaption': ['Neuronen der Community auf null gesetzt. Besteht bei KL ≥ τₙ.', "The community's neurons zero-ablated. Passes at KL ≥ τₙ."],
  'test.suffCaption': ['Alle Neuronen der beteiligten MLP-Layer auf null, nur Community und Always-on-Hubs bleiben. Besteht bei KL ≤ τₛ.', 'All neurons of the involved MLP layers zero-ablated except the community and the always-on hubs. Passes at KL ≤ τₛ.'],
  'test.layerCaption': ['Nur die Always-on-Hubs bleiben; sie allein müssen scheitern. Besteht bei KL ≥ τₗ.', 'Only the always-on hubs are kept; they alone must fail. Passes at KL ≥ τₗ.'],
  'test.none': ['Diese Detaildatei enthält keine Testverteilungen.', 'This detail file has no test distributions.'],
  'fam.intro': ['Fassungen dieser Community bei anderen Auflösungen γ.', 'Versions of this community at other resolutions γ.'],
  'fam.single': ['Dieses Release führt in jeder Familie nur die Community selbst; Verwandte über γ hinweg zeigen die überlappenden Communities.', 'This release lists only the community itself in each family; relatives across γ show up among the overlapping communities.'],
  'fam.self': ['diese', 'this one'],
  'fam.canonical': ['kanonisch', 'canonical'],
  'fam.community': ['Community', 'Community'],
  'fam.neurons': ['Neuronen', 'Neurons'],
  'fam.prompts': ['Prompts', 'Prompts'],
  'pr.intro': ['Beispiele aus den {n} zurückgehaltenen Prompts, auf denen die Community im Hauptbereich notwendig und hinreichend ist (die Detaildatei enthält {file}).', 'Examples from the {n} held-out prompts on which the community is necessary and sufficient on its main span (the detail file holds {file}).'],
  'pr.introLocal': ['Beispiele aus den {n} Prompts der Welt, auf denen die Community im Hauptbereich notwendig und hinreichend ist (die Detaildatei enthält {file}).', 'Examples from the {n} prompts of the world on which the community is necessary and sufficient on its main span (the detail file holds {file}).'],
  'pr.sort': ['Sortieren nach', 'Sort by'],
  'pr.sortNec': ['KL notwendig, höchste zuerst', 'KL necessity, highest first'],
  'pr.sortSuff': ['KL hinreichend, niedrigste zuerst', 'KL sufficiency, lowest first'],
  'pr.sortLayer': ['KL Layer, höchste zuerst', 'KL layers, highest first'],
  'pr.sortFile': ['Reihenfolge der Datei', 'file order'],
  'pr.showing': ['{n} von {total} gezeigt', '{n} of {total} shown'],
  'pr.more': ['{n} weitere', '{n} more'],
  'pr.all': ['Alle {n} zeigen', 'Show all {n}'],
  'pr.fewer': ['Weniger zeigen', 'Show fewer'],
  'pr.legend': ['Kontext: etwa die letzten 200 Zeichen bis zum markierten Wort. Danach folgt im Dokument das genannte Token (das Ziel); die drei Spalten zeigen die drei wahrscheinlichsten Tokens des Modells. ␣ Leerzeichen, ↵ Zeilenumbruch, ⇥ Tab, ⟨U+…⟩ Steuerzeichen.', "Context: about the last 200 characters, up to the highlighted word. The token shown next (the target) is the one that actually follows in the document; the three columns list the model's own top 3. ␣ space, ↵ newline, ⇥ tab, ⟨U+…⟩ control character."],
  'pr.legendNoDist': ['Kontext: etwa die letzten 200 Zeichen bis zum markierten Wort. Danach folgt im Dokument das genannte Token (das Ziel); die wahrscheinlichsten Tokens des Modells enthält diese Detaildatei nicht. ␣ Leerzeichen, ↵ Zeilenumbruch, ⇥ Tab, ⟨U+…⟩ Steuerzeichen.', "Context: about the last 200 characters, up to the highlighted word. The token shown next (the target) is the one that actually follows in the document; this detail file does not hold the model's own top tokens. ␣ space, ↵ newline, ⇥ tab, ⟨U+…⟩ control character."],
  'pr.legendIds': ['Kontext: die letzten Token-IDs ⟨id⟩ bis zur markierten; diese lokale Welt wurde ohne Tokenizer gebaut, das Anfangs-Token (begin of text) gehört dazu. Danach folgt im Dokument das genannte Token (das Ziel).', 'Context: the last token ids ⟨id⟩, up to the highlighted one; this local world was built without a tokenizer, and the begin-of-text token is included. The token shown next (the target) is the one that actually follows in the document.'],
  'pr.legendTop3': ['Die drei Spalten zeigen die drei wahrscheinlichsten Tokens des Modells.', "The three columns list the model's own top 3."],
  'pr.legendNoTop3': ['Die wahrscheinlichsten Tokens des Modells enthält diese Detaildatei nicht.', "This detail file does not hold the model's own top tokens."],
  'pr.next': ['im Dokument folgt:', 'next in the document:'],
  'pr.base': ['Volles Modell', 'Full model'],
  'pr.ablated': ['Community abgeschaltet', 'Community ablated'],
  'pr.ablatedSub': ['(notwendig)', '(necessity)'],
  'pr.only': ['Nur die Community', 'Only the community'],
  'pr.onlySub': ['(hinreichend)', '(sufficiency)'],
  'pr.isTarget': ['tatsächliches nächstes Token', 'actual next token'],
  'pr.none': ['Die Detaildatei enthält keine Prompts.', 'The detail file has no prompts.'],
  'kl.nec': ['notw.', 'nec'],
  'kl.suff': ['hinr.', 'suff'],
  'kl.layer': ['Layer', 'layer'],
  'kl.pass': ['besteht', 'passes'],
  'kl.fail': ['besteht nicht', 'fails'],
  'kl.necTip': ['KL(sauber ‖ Community auf null); notwendig bei KL ≥ {tau}', 'KL(clean ‖ community zero-ablated); necessary at KL ≥ {tau}'],
  'kl.suffTip': ['KL(sauber ‖ nur Community und Hubs); hinreichend bei KL ≤ {tau}', 'KL(clean ‖ only community and hubs); sufficient at KL ≤ {tau}'],
  'kl.layerTip': ['KL(sauber ‖ nur die Hubs); Layer notwendig bei KL ≥ {tau}', 'KL(clean ‖ only the hubs); layers necessary at KL ≥ {tau}'],
  'act.copyId': ['ID kopieren', 'Copy ID'],
  'act.copyLink': ['Link kopieren', 'Copy link'],
  'act.copyMd': ['Markdown kopieren', 'Copy Markdown'],
  'act.copyRef': ['Referenz kopieren', 'Copy reference'],
  'act.explorer': ['Im Goodfire-Explorer', 'In the Goodfire explorer'],
  'act.print': ['Drucken', 'Print'],
  'act.printTip': ['Diese Seite drucken (mit allen Prompts)', 'Print this page (with every prompt)'],
  'act.similar': ['Ähnliche', 'Similar'],
  'act.overlap': ['Überlappende', 'Overlapping'],

  // ---------------------------------------------------------------- neuron page
  'n.kicker': ['Neuron', 'Neuron'],
  'n.where': ['Layer {layer} · Index {index} · ein MLP-Neuron von Llama-3.1-8B', 'Layer {layer} · index {index} · an MLP neuron of Llama-3.1-8B'],
  'n.whereLocal': ['Layer {layer} · Index {index} · ein MLP-Neuron der lokalen Welt {name}', 'Layer {layer} · index {index} · an MLP neuron of the local world {name}'],
  'n.hub': ['Always-on-Hub', 'always-on hub'],
  'n.hubTitle': ['Always-on-Hub', 'Always-on hub'],
  'n.hubText': ['Dieses Neuron ist für fast jeden Prompt wichtig. Es wurde aus jeder Community entfernt und bleibt in jedem Hinreichend-Test erhalten.', 'This neuron matters for almost every prompt. It was removed from every community and is kept alive in every sufficiency test.'],
  'n.search': ['In der Suche', 'In the search'],
  'n.communities': [['{n} Community enthält dieses Neuron', '{n} Communities enthalten dieses Neuron'], ['{n} community contains this neuron', '{n} communities contain this neuron']],
  'n.none': ['Keine Community enthält dieses Neuron.', 'No community contains this neuron.'],
  'n.nonePartial': ['Keine der gespiegelten Communities enthält dieses Neuron.', 'None of the mirrored communities contains this neuron.'],
  'n.nonePartialLocal': ['Keine der Communities, deren Detaildatei sich in diesem lokalen Release lesen lässt, enthält dieses Neuron.', 'None of the communities whose detail file can be read in this local release contains this neuron.'],
  'n.noneHub': ['Als Always-on-Hub gehört es zu keiner Community.', 'As an always-on hub it belongs to no community.'],
  'n.wholeNote': ['Gezählt über alle Neuronen jeder Community, nicht nur über die ihres Hauptbereichs.', 'Counted over all neurons of each community, not only those of its main span.'],
  // the server's coverage notes (serverNote below), in parts
  'note.partial': [['Berücksichtigt ist nur {n} von {total} Communities, die einzige mit gespiegelter Detaildatei ({what}).', 'Berücksichtigt sind nur die {n} von {total} Communities mit gespiegelter Detaildatei ({what}).'], ['Only {n} of {total} communities is covered, the only one with a mirrored detail file ({what}).', 'Only the {n} of {total} communities with a mirrored detail file are covered ({what}).']],
  'note.partialNone': ['Noch ist keine Detaildatei gespiegelt: Berücksichtigt ist keine der {total} Communities ({what}).', 'No detail file is mirrored yet: none of the {total} communities is covered ({what}).'],
  'note.absent': [['{n} weitere Community hat keine Detaildatei im Release.', '{n} weitere Communities haben keine Detaildatei im Release.'], ['{n} more community has no detail file in the release.', '{n} more communities have no detail file in the release.']],
  'note.partialAdvice': ['Eine vollständige Antwort braucht die Detaildateien aller Communities; sie alle zu spiegeln, entscheidet der Betreiber (auf der Kommandozeile), und es braucht Goodfires Zustimmung.', "A complete answer needs the detail files of all communities; mirroring all of them is the operator's decision (on the command line) and needs Goodfire's consent."],
  'note.partialLocal': [['Berücksichtigt ist nur {n} von {total} Communities, die einzige, deren Detaildatei sich in diesem lokalen Release lesen lässt ({what}).', 'Berücksichtigt sind nur die {n} von {total} Communities, deren Detaildateien sich in diesem lokalen Release lesen lassen ({what}).'], ['Only {n} of {total} communities is covered, the only one whose detail file can be read in this local release ({what}).', 'Only the {n} of {total} communities whose detail files can be read in this local release are covered ({what}).']],
  'note.partialLocalNone': ['In diesem lokalen Release lässt sich keine Detaildatei lesen: Berücksichtigt ist keine der {total} Communities ({what}).', 'No detail file can be read in this local release: none of the {total} communities is covered ({what}).'],
  'note.partialLocalAdvice': ['Die übrigen brauchen einen neuen Build des Releases (communities local build).', 'The others need the release built again (communities local build).'],
  'note.overlaps': ['Überlappungen', 'overlaps'],
  'note.neurons': ['Neuron-Abfrage', 'neuron look-up'],
  'note.neuronFilters': ['Neuron-Filter', 'neuron filters'],
  'note.prompts': ['Prompt-Suche', 'prompt search'],
  'note.seed': ['Zufällige Reihenfolge mit dem Startwert {seed}; mit seed:{seed} in der Suche bleibt sie beim Blättern erhalten und lässt sich wiederholen.', 'Random order, seed {seed}; add seed:{seed} to the query to page through or repeat this order.'],
  'note.seedOtherSort': ['seed:{seed} bestimmt nur die Reihenfolge von sort:random; diese Antwort ist nach sort:{sort} sortiert (die andere Sortierung weglassen oder sort:random ergänzen, um in der zufälligen Reihenfolge zu blättern).', 'seed:{seed} orders only sort:random; this answer is sorted by {sort} (leave out the other sort, or add sort:random, to page through the random order).'],
  // why the list of similar communities is empty (the server's X-NC-Note; serverNote below)
  'similar.noWords': ['Community {id} hat weder Label noch Beschreibung, die sich vergleichen ließen (die Ähnlichkeit vergleicht ihre Wörter).', 'Community {id} has no label or description to compare (similarity compares their words).'],
  'similar.noShared': ['Keine andere Community hat in Label oder Beschreibung ein Wort mit denen von Community {id} gemeinsam.', "No other community's label or description shares a word with those of community {id}."],
  'similar.noSharedText': ['Label und Beschreibung keiner Community haben ein Wort mit diesem Text gemeinsam.', "No community's label or description shares a word with this text."],
  'similar.unlabelled': ['Die Communities dieses Releases haben keine Labels; es gibt also noch nichts zu vergleichen.', 'The communities of this release are unlabelled, so there is nothing to compare yet.'],

  // ---------------------------------------------------------------- in a frame, or a window another site opened
  'gate.community': ['Community', 'Community'],
  'gate.title': ['Über eine andere Seite geöffnet', 'Opened through another page'],
  'gate.text': ['Eine andere Seite zeigt diese in einem Rahmen oder hat ihr Fenster geöffnet und kann ihre Adresse setzen. Communities und Neuronen aus der Adresse öffnen sich deshalb erst auf Klick: Die andere Seite soll diesen Server keine Daten laden lassen.', 'Another page shows this one in a frame or opened its window, and can set its address. Communities and neurons named in the address therefore open only when you click: the other page must not make this server load data.'],
  'gate.openCommunity': ['Community {id} öffnen', 'Open community {id}'],
  'gate.openNeuron': ['Neuron {ref} öffnen', 'Open neuron {ref}'],
  'frame.noTab': ['Hat sich kein neuer Tab geöffnet, lässt dieser Rahmen (oder der Browser) die Seite keine neuen Fenster öffnen.', 'If no new tab opened, this frame (or the browser) does not let the page open new windows.'],
  'frame.noPrint': ['Dieser Rahmen lässt die Seite nicht drucken.', 'This frame does not let the page print.'],
  'frame.openOwn': ['Die Adresse kopieren und in einem eigenen Tab öffnen:', 'Copy the address and open it in a tab of its own:'],
  'frame.address': ['Adresse', 'Address'],
  'frame.copy': ['Adresse kopieren', 'Copy address'],
  'frame.titleTab': ['Neuer Tab', 'New tab'],
  'frame.titlePrint': ['Drucken', 'Print'],
  'frame.titleReady': ['Dokument geladen', 'Document loaded'],
  'frame.ready': ['Das Dokument ist da, hat aber zu lange gebraucht: Einen neuen Tab öffnet der Browser nur gleich nach einem Klick.', 'The document is here, but it took too long: the browser opens a new tab only right after a click.'],
  'frame.openDoc': ['Dokument öffnen', 'Open document'],

  // ---------------------------------------------------------------- mirror
  'mirror.loading': ['Spiegel-Status wird geladen …', 'Loading the mirror status…'],
  'mirror.unknown': ['Spiegel-Status unbekannt', 'Mirror status unknown'],
  'mirror.status': ['{n} von {total} Detaildateien gespiegelt', '{n} of {total} detail files mirrored'],
  'mirror.meter': ['Anteil gespiegelter Detaildateien', 'Share of mirrored detail files'],
  'mirror.stored': ['{size} lokal', '{size} stored'],
  'mirror.damaged': [['{n} beschädigte Datei', '{n} beschädigte Dateien'], ['{n} damaged file', '{n} damaged files']],
  'mirror.complete': ['Alle Detaildateien liegen lokal; die Seite funktioniert vollständig offline.', 'All detail files are local; the page works fully offline.'],
  'mirror.all': ['Alle spiegeln', 'Mirror all'],
  'mirror.allHint': ['lädt die fehlenden Detaildateien im Hintergrund.', 'downloads the missing detail files in the background.'],
  'mirror.consent': ['Goodfires Bedingungen erlauben die persönliche, nicht-kommerzielle Nutzung der Daten; vor einem vollständigen Spiegel bitte Goodfire um Zustimmung fragen.', "Goodfire's terms allow personal, non-commercial use of the data; ask Goodfire for consent before making a full mirror."],
  'mirror.offline': ['Der Server läuft offline (NC_OFFLINE=1); Downloads sind abgeschaltet.', 'The server runs offline (NC_OFFLINE=1); downloads are switched off.'],
  'mirror.notAllowed': ['Spiegeln ist auf diesem Server abgeschaltet (NC_ALLOW_MIRROR=0).', 'Mirroring is switched off on this server (NC_ALLOW_MIRROR=0).'],
  'mirror.readOnly': ['Das Datenverzeichnis dieses Servers ist schreibgeschützt: Er spiegelt nichts und lädt nichts nach; er liest den vorhandenen Spiegel, wie er ist.', "This server's data directory is read-only: it mirrors and downloads nothing, and serves the existing mirror as it is."],
  'mirror.noJobs': ['Spiegel-Jobs sind auf diesem Server abgeschaltet: Ein Job darf keine Community umfassen (NC_MAX_MIRROR_COMMUNITIES unter 1).', 'Mirror jobs are switched off on this server: a job may cover no community (NC_MAX_MIRROR_COMMUNITIES below 1).'],
  'mirror.confirm': ['Alle fehlenden Detaildateien jetzt herunterladen?', 'Download all missing detail files now?'],
  'mirror.confirmPlan': [['{n} Detaildatei (etwa {size}) jetzt herunterladen?', '{n} Detaildateien (etwa {size}) jetzt herunterladen?'], ['Download {n} detail file (about {size}) now?', 'Download {n} detail files (about {size}) now?']],
  'mirror.download': ['Herunterladen', 'Download'],
  'mirror.started': ['Spiegeln gestartet.', 'Mirroring started.'],
  'mirror.queued': ['In der Warteschlange …', 'Queued…'],
  'mirror.running': ['Spiegeln: {done} von {total} Dateien', 'Mirroring: {done} of {total} files'],
  'mirror.progress': ['Fortschritt', 'Progress'],
  'mirror.cancel': ['Abbrechen', 'Cancel'],
  'mirror.cancelled': ['Spiegeln abgebrochen.', 'Mirroring cancelled.'],
  'mirror.done': [['Fertig: {n} Datei geladen', 'Fertig: {n} Dateien geladen'], ['Done: {n} file downloaded', 'Done: {n} files downloaded']],
  'mirror.absentPart': ['{n} nicht im Release', '{n} not in the release'],
  'mirror.failedPart': ['{n} fehlgeschlagen', '{n} failed'],
  'mirror.failed': ['Spiegeln fehlgeschlagen', 'Mirroring failed'],
  'mirror.lost': ['Der Server kennt diesen Auftrag nicht mehr.', 'The server no longer knows this job.'],
  'mirror.forbidden': ['Spiegeln nicht erlaubt', 'Mirroring not allowed'],
  'mirror.conflict': ['Spiegeln nicht möglich', 'Mirroring not possible'],
  'mirror.busy': ['Zu viele Aufträge, bitte später erneut versuchen', 'Too many jobs, please try again later'],
  'mirror.localComplete': [['Lokale Welt: Ihre {n} Detaildatei liegt in ihrem Verzeichnis; nichts wird heruntergeladen.', 'Lokale Welt: Alle {n} Detaildateien liegen in ihrem Verzeichnis; nichts wird heruntergeladen.'], ['Local world: its {n} detail file is in its directory; nothing is downloaded.', 'Local world: all {n} detail files are in its directory; nothing is downloaded.']],
  'mirror.localPartial': ['Lokale Welt: {n} von {total} Detaildateien liegen in ihrem Verzeichnis; nichts wird heruntergeladen.', 'Local world: {n} of {total} detail files are in its directory; nothing is downloaded.'],
};

const locales = { de: 'de-DE', en: 'en-US' };
const rules = new Map();
const numbers = new Map();

function cached(map, make) {
  let v = map.get(lang);
  if (!v) map.set(lang, (v = make(locales[lang] || 'en-US')));
  return v;
}

function pick(entry, count) {
  if (!Array.isArray(entry)) return entry;
  if (typeof count !== 'number' || !Number.isFinite(count)) return entry[1];
  return cached(rules, (loc) => new Intl.PluralRules(loc)).select(count) === 'one' ? entry[0] : entry[1];
}

/**
 * The text of `key` in the current language; `fallback` (or the key) when there is none.
 * Plural forms follow the raw number vars.count ?? vars.n; number values are formatted.
 */
export function t(key, vars, fallback) {
  const entry = S[key];
  if (!entry) return fallback != null ? String(fallback) : key;
  const raw = entry[lang === 'de' ? 0 : 1];
  let s = pick(raw, vars ? (vars.count ?? vars.n) : null);
  if (vars) {
    s = s.replace(/\{(\w+)\}/g, (m, name) => {
      const v = vars[name];
      if (v == null) return m;
      return typeof v === 'number' ? cached(numbers, (loc) => new Intl.NumberFormat(loc)).format(v) : String(v);
    });
  }
  return s;
}

/** Display name of a behaviour class (the release's English name for unknown ids). */
export function className(id, fallback) {
  return t(`class.${id}`, null, fallback || id || '?');
}

// The coverage notes of the server (service.py, _coverage_note), every wording it sends; <what> is
// "neuron filters cover", "prompt search covers", "neuron look-ups cover" or "overlaps cover":
//   Goodfire: "<what> only the N of M communities whose detail files are mirrored[ (K more have no
//   detail file in the release)]; a complete answer needs the detail files of all communities, and
//   mirroring all of them is the operator's decision (on the command line) and needs Goodfire's consent"
//   local: "<what> only the N of M communities whose detail files can be read in this local release;
//   the others need the release built again (`communities local build`)"
// A note matches as a whole or not at all: any other wording is shown in the server's own words.
const NUM = '(\\d{1,3}(?:,\\d{3})+|\\d+)';
const NOTE_GOODFIRE = new RegExp(`^(.+?) covers? only the ${NUM} of ${NUM} communities whose detail files are mirrored(?: \\(${NUM} more have no detail file in the release\\))?; a complete answer needs the detail files of all communities, and mirroring all of them is the operator's decision \\(on the command line\\) and needs Goodfire's consent\\.?$`);
const NOTE_LOCAL = new RegExp(`^(.+?) covers? only the ${NUM} of ${NUM} communities whose detail files can be read in this local release; the others need the release built again \\(\`communities local build\`\\)\\.?$`);
const SEED_RE = /^random order, seed (\d{1,15}); add seed:\1 to (?:the query to page through or repeat this order|repeat it)\.?$/i;
// seed:N next to another order (search.py, parse_query): the seed orders only sort:random
const SEED_OTHER_SORT_RE = /^seed:(\d{1,15}) orders only sort:random; this answer is sorted by ([a-z]+) \(leave out the other sort, or add sort:random, to page through the random order\)\.?$/;
// Why a list of similar communities is empty (X-NC-Note of api/v1/similar; service.py,
// similar_with_note), with the remark of a release without labels at its end, or not.
const SIMILAR_NOTES = [
  [/^community (\d{1,12}) has no label or description to compare \(similarity compares their words\)$/, 'similar.noWords'],
  [/^no other community's label or description shares a word with those of community (\d{1,12})$/, 'similar.noShared'],
  [/^no community's label or description shares a word with this text()$/, 'similar.noSharedText'],
];
const UNLABELLED_RELEASE = '; the communities of this release are unlabelled, so there is nothing to compare yet';
const NOTE_WHAT = {
  'prompt search': 'note.prompts', 'neuron look-ups': 'note.neurons', 'neuron look-up': 'note.neurons',
  'neuron filters': 'note.neuronFilters', 'neuron filter': 'note.neuronFilters', overlaps: 'note.overlaps',
};

// Why the server downloads nothing, every reason it gives: why a detail file that is not mirrored is not fetched
// (upstream.py: OFFLINE_REASON, NO_REMOTE_FETCH_REASON, READ_ONLY_REASON; a not_mirrored error ends with it:
// "<file> is not in the local mirror and <reason>"), and why it runs no mirror job (service.py,
// mirror_job_refusal: the `refusal` of GET api/v1/mirror; a local release says its own).  A reason matches as a
// whole or not at all; the page shows any other in the server's own words, so it never names a cause (a setting
// the operator would change) that the server did not give.
const FETCH_REASONS = new Map([
  ['offline mode is on (NC_OFFLINE=1 / --offline): nothing is downloaded', 'c.notMirroredOffline'],
  ['fetching files on demand is switched off on this server (NC_ALLOW_REMOTE_FETCH=0)', 'c.notMirroredNoFetch'],
  ['the data directory is read-only for this server: nothing fetched could be kept', 'c.notMirroredReadOnly'],
]);
const MIRROR_REFUSALS = new Map([
  ['mirror jobs are switched off on this server (NC_ALLOW_MIRROR=0)', 'mirror.notAllowed'],
  ['the server is offline (NC_OFFLINE=1); nothing can be downloaded', 'mirror.offline'],
  ['the data directory of this server is read-only: nothing downloaded could be kept (a finished mirror on a read-only mount is served as it is)', 'mirror.readOnly'],
  ['a mirror job may cover no community on this server (NC_MAX_MIRROR_COMMUNITIES is below 1)', 'mirror.noJobs'],
]);
const NOT_MIRRORED_RE = /^\S+ is not in the local mirror and (.+)$/;

/** A reason above, as the server says it on its own, in the interface language; null for any other wording. */
function knownReason(s) {
  const key = MIRROR_REFUSALS.get(s) ?? FETCH_REASONS.get(s);
  return key ? t(key) : null;
}

/**
 * Why the server downloads nothing (above), in the interface language: a reason, the refusal of mirror jobs, or
 * a not_mirrored error's detail, which names the file (the community's, which the page shows anyway) and ends
 * with the reason; null for a wording the page does not know (the caller then shows the server's own words).
 */
export function serverReason(text) {
  const s = String(text || '').trim();
  const detail = NOT_MIRRORED_RE.exec(s);
  return knownReason(s) ?? (detail && FETCH_REASONS.has(detail[1]) ? t(FETCH_REASONS.get(detail[1])) : null);
}

/**
 * A note of the server (English) in the interface language, where its wording is known (the seed of a
 * random order or a seed next to another order, why no community is similar, the coverage notes above,
 * each whole, and the reasons for downloading nothing above, each on its own); the server's own
 * words otherwise: never a sentence half in German, half in English, and nothing of it left out.
 */
export function serverNote(text) {
  const s = String(text || '');
  const reason = knownReason(s.trim());
  if (reason) return reason;
  const seed = SEED_RE.exec(s);
  if (seed) return t('note.seed', { seed: seed[1] }); // a string: a seed is not written as 650,704
  const otherSort = SEED_OTHER_SORT_RE.exec(s);
  if (otherSort) return t('note.seedOtherSort', { seed: otherSort[1], sort: otherSort[2] });
  const bare = s.endsWith(UNLABELLED_RELEASE) ? s.slice(0, -UNLABELLED_RELEASE.length) : s;
  for (const [re, key] of SIMILAR_NOTES) {
    const sim = re.exec(bare);
    if (sim) return bare === s ? t(key, { id: sim[1] }) : `${t(key, { id: sim[1] })} ${t('similar.unlabelled')}`;
  }
  const goodfire = NOTE_GOODFIRE.exec(s);
  const local = goodfire ? null : NOTE_LOCAL.exec(s);
  const m = goodfire || local;
  const whatKey = m && Object.hasOwn(NOTE_WHAT, m[1]) ? NOTE_WHAT[m[1]] : null;
  if (!whatKey) return s;
  const num = (v) => Number(String(v).replace(/,/g, ''));
  const vars = { n: num(m[2]), total: num(m[3]), what: t(whatKey) };
  if (local) return `${t(vars.n ? 'note.partialLocal' : 'note.partialLocalNone', vars)} ${t('note.partialLocalAdvice')}`;
  const absent = goodfire[4] != null ? `${t('note.absent', { n: num(goodfire[4]) })} ` : '';
  return `${t(vars.n ? 'note.partial' : 'note.partialNone', vars)} ${absent}${t('note.partialAdvice')}`;
}
