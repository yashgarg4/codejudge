install:
	pip install -r requirements.txt

eval:
	python scripts/run_eval.py

dashboard:
	streamlit run codejudge/dashboard/app.py

test:
	pytest codejudge/tests/ -v
