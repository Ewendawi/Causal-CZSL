
CURRENT_DIR=$(pwd)

mkdir data
cd data

# download datasets and splits
# wget -c http://wednesday.csail.mit.edu/joseph_result/state_and_transformation/release_dataset.zip -O mitstates.zip


# MIT-States
unzip mitstates.zip 'release_dataset/images/*' -d mit_states/
mv mit_states/release_dataset/images mit_states/images/
rm -r mit_states/release_dataset
rename "s/ /_/g" mit_states/images/*

