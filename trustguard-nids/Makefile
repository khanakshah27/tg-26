.PHONY: test reproduce reproduce-quick
test:
	python -m pytest -q
reproduce:
	JOBS=$${JOBS:-4} scripts/reproduce_all.sh
reproduce-quick:
	QUICK=1 JOBS=$${JOBS:-4} scripts/reproduce_all.sh
