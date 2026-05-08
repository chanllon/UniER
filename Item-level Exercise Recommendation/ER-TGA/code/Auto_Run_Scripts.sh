Name=('ASSISTments2017')
Age=10
N=12
for name in "${Name[@]}"
do
	python main.py "$name" $Age "$N" > ../fin_res/assist2017/recommend.txt &
done