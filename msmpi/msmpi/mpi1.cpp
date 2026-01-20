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

	long problem_size;
	std::string ad_flag = "";

	std::fstream res_file;
	res_file.open("A:/educ/supercomp/msmpi/results.txt", std::ios::app);

	std::mt19937_64 engine(42);
	unsigned long gen_min_val = 0;
	unsigned long gen_max_val = 4294967295UL;
	std::random_device rd;

	long double par_st_time, par_fin_time, par_time;

	long N = std::atoi(argv[2]);

	int ProcRank, ProcNum;

	std::vector<unsigned long> victim(N);
	{
		std::mt19937_64 thread_engine(engine);
		std::uniform_int_distribution<unsigned long> distribution(gen_min_val, gen_max_val);
		for (long i = 0; i < static_cast<long>(victim.size()); ++i)
		{
			victim[i] = distribution(thread_engine);
		}
	}
	unsigned long max_victim{ 0 };
	unsigned long local_maxim{ 0 };

	MPI_Init(argc, &argv);
	par_st_time = MPI_Wtime();

	MPI_Comm_rank(MPI_COMM_WORLD, &ProcRank);
	MPI_Comm_size(MPI_COMM_WORLD, &ProcNum);

	MPI_Bcast(victim.data(), N, MPI_LONG, 0, MPI_COMM_WORLD);

	long k{ N };
	long i1 = k * ProcRank;
	long i2 = k * (ProcRank + 1);
	if (ProcRank == ProcNum - 1) i2 = N;

	for (int q = i1; q < i2; q++)
	{
		if (victim[q] > local_maxim)
			local_maxim = victim[q];
	}

	MPI_Reduce(&local_maxim, &max_victim, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

	if (ProcRank == 0)
	{
		par_fin_time = MPI_Wtime();
		par_time = par_fin_time - par_st_time;

		if (res_file.is_open())
		{
			res_file << '1' << ';' << q_threads << ';' << N << ';' << par_time << std::endl;
		}
	}

	MPI_Finalize();
	res_file.close();
}