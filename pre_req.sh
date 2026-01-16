# create virtual python env
python -m venv venv

# activate venv
source venv/bin/activate

# init submodule
git submodule update --init --recursive --remote

# install base reqs
pip install -r requirements.txt

# install artemis reqs
pip install -e ./submodules/artemis

# alter line
echo "Altering old pandas line"
sed -i 's/pd.concat(\[df, high_coverage_df\], 0)/pd.concat([df, high_coverage_df], axis=0)/g' ./submodules/artemis/artemis/scripts/preprocess_artemis_data.py
echo "Done altering line"
