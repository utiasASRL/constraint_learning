results_sparsity_server:
	- mkdir _results_sparsity_server
	- rsync -avz -e 'ssh' fdu@192.168.42.7:/home/fdu/constraint_learning/_results_sparsity/* _results_sparsity_server/ --exclude-from='utils/exclude-server.txt' --exclude="*.pdf"

results_sparsity:
	- mkdir _results_sparsity
	PYTHONPATH=. python _scripts/generate_sparsity_results.py --directory="_results_sparsity" --overwrite

results_sparsity_test:
	- mkdir _results_sparsity_test
	MPLBACKEND=Agg PYTHONPATH=. python _scripts/generate_sparsity_results.py --directory="_results_sparsity_test" --overwrite --debug

results_sparsity_test_range_only:
	- mkdir _results_sparsity_test
	MPLBACKEND=Agg PYTHONPATH=. python _scripts/generate_sparsity_results.py --directory="_results_sparsity_test" --overwrite --debug --no-matrix-weighted

results_sparsity_test_matrix_weighted:
	- mkdir _results_sparsity_test
	MPLBACKEND=Agg PYTHONPATH=. python _scripts/generate_sparsity_results.py --directory="_results_sparsity_test" --overwrite --debug --no-range-only

results_server_plot:
	- mkdir _results_server_v3
	- rsync -avz -e 'ssh' fdu@192.168.42.7:/home/fdu/constraint_learning/_results_v4/* _results_server_v3/ --exclude-from='utils/exclude-server.txt' --exclude="*.pdf"
	python _scripts/generate_all_results.py --directory="_results_server_v3"

results_test:
	python _scripts/generate_all_results.py --overwrite --small --directory="_results_test" --n_seeds=1 

results_generate:
	python _scripts/generate_all_results.py --overwrite --directory="_results_v4" --n_seeds=3

results_generate_continue:
	python _scripts/generate_all_results.py --directory="_results_v4" --n_seeds=3
