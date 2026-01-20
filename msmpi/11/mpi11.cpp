#include "mpi.h"
#include <stdio.h>
#include <string>
#include <fstream>
#include <math.h>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <vector>
#include <random>

using namespace std;

int main(int* argc, char** argv)
{
	unsigned int q_threads = std::atoi(argv[1]);

	std::string ad_flag = "";

	std::fstream res_file;
	res_file.open("A:/educ/supercomp/msmpi/results.txt", std::ios::app);

	long double par_st_time, par_fin_time, par_time;

	long N = std::atoi(argv[2]);

	int ProcRank, ProcNum;

	MPI_Init(argc, &argv);
	par_st_time = MPI_Wtime();

	MPI_Comm_rank(MPI_COMM_WORLD, &ProcRank);
	MPI_Comm_size(MPI_COMM_WORLD, &ProcNum);

	if (ProcRank == 0)
	{
		par_fin_time = MPI_Wtime();
		par_time = par_fin_time - par_st_time;

		if (res_file.is_open())
		{
			res_file << '3' << ';' << q_threads << ';' << N << ';' << par_time << std::endl;
		}
	}

	MPI_Finalize();
	res_file.close();
}