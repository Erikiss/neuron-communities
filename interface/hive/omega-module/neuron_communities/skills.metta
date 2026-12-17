; Read-only skills; the Python membrane calls the hive app neuron-communities as this mind.
(= (nc-search $json) (py-call (nc_hive.search $json)))
(= (nc-community $json) (py-call (nc_hive.community $json)))
(= (nc-neuron $json) (py-call (nc_hive.neuron $json)))
(= (nc-similar $json) (py-call (nc_hive.similar $json)))
(= (nc-overlap $json) (py-call (nc_hive.overlap $json)))
(= (nc-stats) (py-call (nc_hive.stats)))
