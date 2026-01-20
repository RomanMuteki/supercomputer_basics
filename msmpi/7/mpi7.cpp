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
#include <thread>
#include <chrono>

void my_sleep(float millis) {
	std::this_thread::sleep_for(std::chrono::duration<float, std::milli>(millis));
}

int main(int argc, char** argv)
{
	unsigned int q_threads = std::atoi(argv[1]);
	float q_for_div = q_threads;

	int mes_size = std::atoi(argv[2]);

	float sleep_time_total = std::atof(argv[3]);

	int iters = 8;

	std::fstream res_file;
	res_file.open("A:/educ/supercomp/msmpi/results.txt", std::ios::app);
	//std::cerr << "open file" << '\n';

	long double par_st_time, par_fin_time, par_time;

	float sleep_per_proc = sleep_time_total / q_threads / iters;

	int ProcRank, ProcNum;

	int* data = new int[mes_size];
	for (int i = 0; i < mes_size; i++) {
		data[i] = (i % 128);
	}
	int* recv_buf = new int[mes_size];

	MPI_Status Status;
	MPI_Request request;
	MPI_Init(&argc, &argv);
	//std::cerr << "started mpi" << '\n';
	par_st_time = MPI_Wtime();
	MPI_Comm_rank(MPI_COMM_WORLD, &ProcRank);
	MPI_Comm_size(MPI_COMM_WORLD, &ProcNum);

	MPI_Bcast(data, mes_size, MPI_INT, 0, MPI_COMM_WORLD);
	//std::cerr << "BC complete" << '\n';
	if (ProcRank % 2 == 1)
	{
		for (int i = 0; i < iters; i++)
		{
			request = MPI_REQUEST_NULL;
			MPI_Isend(data, mes_size, MPI_INT, ProcRank - 1, i, MPI_COMM_WORLD, &request);
			my_sleep(sleep_per_proc);
			if (request != MPI_REQUEST_NULL) {
				MPI_Wait(&request, &Status);
			}
			//std::cerr << "sent" + std::to_string(ProcRank) << '\n';
		}
	}
	else
	{
		for (int i = 0; i < iters; i++)
		{
			my_sleep(sleep_per_proc);
			if (ProcRank < ProcNum - 1)
			{
				request = MPI_REQUEST_NULL;
				MPI_Irecv(data, mes_size, MPI_INT, ProcRank + 1, MPI_ANY_TAG, MPI_COMM_WORLD, &request);
				my_sleep(sleep_per_proc);
				if (request != MPI_REQUEST_NULL) {
					MPI_Wait(&request, &Status);
					std::copy(recv_buf, recv_buf + mes_size, data);
				}
				//std::cerr << "recd" + std::to_string(ProcRank) << '\n';
			}
			else { my_sleep(sleep_per_proc); }
		}	
	}
	MPI_Barrier(MPI_COMM_WORLD);
	//std::cerr << "Passed_barrier " + std::to_string(ProcRank) << '\n';
	if (ProcRank == 0) {
		for (int i = 0; i < ProcNum - 1; i++)
		{
			MPI_Recv(data, mes_size, MPI_INT, MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &Status);
			//std::cerr << "redud" << '\n';
		}
	}
	else
	{
		MPI_Send(data, mes_size, MPI_INT, 0, 1, MPI_COMM_WORLD);
		//std::cerr << "scat" + std::to_string(ProcRank) << '\n';
	}

	delete[] data;

	if (ProcRank == 0)
	{
		par_fin_time = MPI_Wtime();
		par_time = par_fin_time - par_st_time;

		if (res_file.is_open())
		{
			res_file << '7' << ';' << q_threads << ';' << mes_size << ';' << sleep_time_total << ';' << par_time << std::endl;
		}
	}

	MPI_Finalize();
	res_file.close();
}