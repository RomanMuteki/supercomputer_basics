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

	int* data = new int[N];
	for (long i = 0; i < N; i++) {
		data[i] = (i % 128);
	}

	MPI_Status Status;
	MPI_Init(argc, &argv);
	par_st_time = MPI_Wtime();
	MPI_Comm_rank(MPI_COMM_WORLD, &ProcRank);
	MPI_Comm_size(MPI_COMM_WORLD, &ProcNum);

	MPI_Barrier(MPI_COMM_WORLD);

	for (int q = 0; q < 1024; q++) {
		if (ProcRank == 0) {
			MPI_Send(data, N, MPI_INT, 1, q, MPI_COMM_WORLD);
			MPI_Recv(data, N, MPI_INT, 1, q, MPI_COMM_WORLD, &Status);
			
		}
		else { // ProcRank == 1
			MPI_Send(data, N, MPI_INT, 0, q, MPI_COMM_WORLD);
			MPI_Recv(data, N, MPI_INT, 0, q, MPI_COMM_WORLD, &Status);
		}
	}

	delete[] data;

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