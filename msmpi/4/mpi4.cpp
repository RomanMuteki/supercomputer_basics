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

static void transpose(int** matrix, int N)
{
	for (int i = 0; i < N; i++) {
		for (int j = i + 1; j < N; j++)
		{
			int tempvar = matrix[i][j];
			matrix[i][j] = matrix[j][i];
			matrix[j][i] = tempvar;
		}
	}
}

int main(int argc, char** argv)
{
	MPI_Init(&argc, &argv);
	int ProcRank{ 0 }, ProcNum{ 0 };
	MPI_Comm_rank(MPI_COMM_WORLD, &ProcRank);
	MPI_Comm_size(MPI_COMM_WORLD, &ProcNum);
	unsigned int q_threads = std::atoi(argv[1]);

    std::string ad_flag = argv[3];

    std::fstream res_file;

    long double par_st_time, par_fin_time, par_time;
    
    long N = std::atoi(argv[2]);
    // Это указатели на будущую память для массивов в куче. Сложна. Управление памятью доставляет боль.
    int** A = nullptr;
    int* dataA = nullptr;
    int** C = nullptr;
    int* dataC = nullptr;
    int** B = nullptr;
    int* dataB = nullptr;
    int** Apart = nullptr;
    int* dataApart = nullptr;

    B = new int* [N];

    dataB = new int[N * N];

    for (int i = 0; i < N; i++) {
        B[i] = &dataB[i * N];
    }
    int p_size = N / ProcNum;
    // Чтобы В и С не сливались
    C = new int* [N];

    dataC = new int[N * N];

    for (int i = 0; i < N; i++) {
        C[i] = &dataC[i * N];
    }

    int** local_a = nullptr;
    int* data_local_a = nullptr;
    int** local_b = nullptr;
    int* data_local_b = nullptr;
    int** local_c = nullptr;
    int* data_local_c = nullptr;
    if (ad_flag == "can")
    {
        int p = (int)(sqrt(ProcNum) + 0.5);
        if (p * p != ProcNum) {
            if (ProcRank == 0) //std::cerr << "Error: ProcNum must be a perfect square for Cannon's algorithm." << std::endl;
            MPI_Finalize();
            return 1;
        }
        int s = N / p;
        if (s * p != N) {
            if (ProcRank == 0) //std::cerr << "Error: N must be divisible by sqrt(ProcNum) for Cannon's algorithm." << std::endl;
            MPI_Finalize();
            return 1;
        }
        int my_row = ProcRank / p;
        int my_col = ProcRank % p;
        local_a = new int* [s];
        data_local_a = new int[s * s];
        for (int i = 0; i < s; i++) {
            local_a[i] = &data_local_a[i * s];
        }
        local_b = new int* [s];
        data_local_b = new int[s * s];
        for (int i = 0; i < s; i++) {
            local_b[i] = &data_local_b[i * s];
        }
        local_c = new int* [s];
        data_local_c = new int[s * s];
        for (int i = 0; i < s; i++) {
            local_c[i] = &data_local_c[i * s];
            for (int j = 0; j < s; j++) {
                local_c[i][j] = 0;
            }
        }
    }

    MPI_Status Status;

    if (ProcRank == (ProcNum - 1) and ad_flag == "lin")
    {
        std::ifstream matrix_file_2;
        matrix_file_2.open("A:/educ/supercomp/openmp/x64/Debug/matrix" + std::to_string(N) + "random.mx");
        if (!matrix_file_2.is_open()) std::cout << 13 << std::endl;
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                matrix_file_2 >> B[i][j];

        matrix_file_2.close();
        //std::cerr << "В loaded on n-1" << std::endl;
    }
    if (ProcNum != 1 and ad_flag == "lin")
    {
        //std::cerr << "Broadcasting B" << std::endl;
        MPI_Bcast(dataB, N * N, MPI_INT, ProcNum - 1, MPI_COMM_WORLD);
        //std::cerr << "В broadcasted" << std::endl;
    }

    if (ProcRank == 0)
    {
        res_file.open("A:/educ/supercomp/msmpi/results.txt", std::ios::app);

        A = new int* [N];

        dataA = new int[N * N];

        for (int i = 0; i < N; i++) {
            A[i] = &dataA[i * N];
        }

        std::ifstream matrix_file_1;
        matrix_file_1.open("A:/educ/supercomp/openmp/x64/Debug/matrix" + std::to_string(N) + ".mx");
        if (!matrix_file_1.is_open()) std::cout << 13 << std::endl;
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                matrix_file_1 >> A[i][j];

        matrix_file_1.close();
        //std::cerr << "A loaded" << std::endl;

        if (ad_flag == "lin")
        {
            par_st_time = MPI_Wtime();
            int start_row{ 0 };
            int end_row{ 0 };
            int block_size{ p_size };

            for (int i = 1; i < ProcNum; i++)
            {
                start_row = i * p_size;
                end_row = ((i + 1) * p_size);
                if (i == ProcNum - 1)
                {
                    end_row = N;
                    block_size = N - (i * p_size);
                }

                Apart = new int* [block_size];
                dataApart = new int[block_size * N];
                for (int i = 0; i < block_size; i++) {
                    Apart[i] = &dataApart[i * N];
                }

                for (int row = 0; row < block_size; row++)
                {
                    for (int col = 0; col < N; col++)
                    {
                        Apart[row][col] = A[start_row + row][col];
                    }
                }

                //std::cerr << "A divided for " + std::to_string(i) << std::endl;
                MPI_Send(dataApart, N * block_size, MPI_INT, i, 'a', MPI_COMM_WORLD);
                //std::cerr << "A sent" << std::endl;
            }
            for (int i = 0; i < p_size; i++)
            {
                for (int j = 0; j < N; j++)
                {
                    C[i][j] = 0;
                    for (int k = 0; k < N; k++)
                        C[i][j] += A[i][k] * B[k][j];
                }
            }
            //std::cerr << C[0][0] << "C calculated on 0" << std::endl;
        }
        else
        {
            std::ifstream matrix_file_2;
            matrix_file_2.open("A:/educ/supercomp/openmp/x64/Debug/matrix" + std::to_string(N) + "random.mx");
            if (!matrix_file_2.is_open()) std::cout << 13 << std::endl;
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j)
                    matrix_file_2 >> B[i][j];
            matrix_file_2.close();
            par_st_time = MPI_Wtime();
            //std::cerr << "B loaded on 0 for Cannon" << std::endl;
            int p = (int)(sqrt(ProcNum) + 0.5);
            int s = N / p;
            int* send_buf = new int[s * s];
            for (int r = 0; r < p; r++) {
                for (int c = 0; c < p; c++) {
                    int dest = r * p + c;
                    if (dest == 0) continue;
                    for (int i = 0; i < s; i++) {
                        for (int j = 0; j < s; j++) {
                            send_buf[i * s + j] = A[r * s + i][c * s + j];
                        }
                    }
                    MPI_Send(send_buf, s * s, MPI_INT, dest, 1, MPI_COMM_WORLD);
                    for (int i = 0; i < s; i++) {
                        for (int j = 0; j < s; j++) {
                            send_buf[i * s + j] = B[r * s + i][c * s + j];
                        }
                    }
                    MPI_Send(send_buf, s * s, MPI_INT, dest, 2, MPI_COMM_WORLD);
                }
            }
            // Copy own blocks
            for (int i = 0; i < s; i++) {
                for (int j = 0; j < s; j++) {
                    local_a[i][j] = A[i][j];
                    local_b[i][j] = B[i][j];
                }
            }
            delete[] send_buf;
            //std::cerr << "Blocks distributed for Cannon" << std::endl;
        }
    }

    // Тут инициализация закончилась.
    // Жуть какая.

    if (ProcRank != 0)
    {
        if (ad_flag == "lin")
        {
            int i{ ProcRank };

            int start_row = i * p_size;
            int end_row = ((i + 1) * p_size);
            int block_size{ p_size };
            if (i == ProcNum - 1)
            {
                end_row = N;
                block_size = N - (i * p_size);
            }

            Apart = new int* [block_size];
            dataApart = new int[block_size * N];
            for (int i = 0; i < block_size; i++) {
                Apart[i] = &dataApart[i * N];
            }
            ////std::cerr << "Waiting A on others" << std::endl;
            MPI_Recv(dataApart, block_size * N, MPI_INT, 0, MPI_ANY_TAG, MPI_COMM_WORLD, &Status);
            //std::cerr << "A got on others" << std::endl;
            for (int j = 0; j < block_size; j++)
            {
                for (int k = 0; k < N; k++)
                {
                    C[p_size * i + j][k] = 0;
                    for (int l = 0; l < N; l++)
                        C[p_size * i + j][k] += Apart[j][l] * B[l][k];
                }
            }
            MPI_Send(C, N * N, MPI_INT, 0, 'c', MPI_COMM_WORLD);
            //std::cerr << "C sent from others" << std::endl;
        }

        else if (ad_flag == "can")
        {
            int p = (int)(sqrt(ProcNum) + 0.5);
            int s = N / p;
            MPI_Recv(data_local_a, s* s, MPI_INT, 0, 1, MPI_COMM_WORLD, &Status);
            MPI_Recv(data_local_b, s* s, MPI_INT, 0, 2, MPI_COMM_WORLD, &Status);
            //std::cerr << "Blocks received on " + std::to_string(ProcRank) + " for Cannon" << std::endl;
        }
    }

    if (ad_flag == "can")
    {
        int p = (int)(sqrt(ProcNum) + 0.5);
        int s = N / p;
        int my_row = ProcRank / p;
        int my_col = ProcRank % p;

        auto shift_left = [&](int* data_local, int tag) {
            int west = my_row * p + (my_col - 1 + p) % p;
            int east = my_row * p + (my_col + 1) % p;
            int* temp = new int[s * s];
            if (my_col % 2 == 0) {
                MPI_Send(data_local, s * s, MPI_INT, west, tag, MPI_COMM_WORLD);
                MPI_Recv(temp, s * s, MPI_INT, east, tag, MPI_COMM_WORLD, &Status);
            }
            else {
                MPI_Recv(temp, s * s, MPI_INT, east, tag, MPI_COMM_WORLD, &Status);
                MPI_Send(data_local, s * s, MPI_INT, west, tag, MPI_COMM_WORLD);
            }
            memcpy(data_local, temp, s * s * sizeof(int));
            delete[] temp;
            };

        auto shift_up = [&](int* data_local, int tag) {
            int north = ((my_row - 1 + p) % p) * p + my_col;
            int south = ((my_row + 1) % p) * p + my_col;
            int* temp = new int[s * s];
            if (my_row % 2 == 0) {
                MPI_Send(data_local, s * s, MPI_INT, north, tag, MPI_COMM_WORLD);
                MPI_Recv(temp, s * s, MPI_INT, south, tag, MPI_COMM_WORLD, &Status);
            }
            else {
                MPI_Recv(temp, s * s, MPI_INT, south, tag, MPI_COMM_WORLD, &Status);
                MPI_Send(data_local, s * s, MPI_INT, north, tag, MPI_COMM_WORLD);
            }
            memcpy(data_local, temp, s * s * sizeof(int));
            delete[] temp;
            };

        for (int shift = 0; shift < my_row; shift++) {
            shift_left(data_local_a, 10);
        }
        for (int shift = 0; shift < my_col; shift++) {
            shift_up(data_local_b, 20);
        }

        for (int k = 0; k < p; k++) {
            for (int ii = 0; ii < s; ii++) {
                for (int jj = 0; jj < s; jj++) {
                    for (int kk = 0; kk < s; kk++) {
                        local_c[ii][jj] += local_a[ii][kk] * local_b[kk][jj];
                    }
                }
            }
            if (k < p - 1) {
                shift_left(data_local_a, 10);
                shift_up(data_local_b, 20);
            }
        }
        //std::cerr << "C block calculated on " << ProcRank << std::endl;
    }

    if (ad_flag == "can" && ProcRank != 0)
    {
        int p = (int)(sqrt(ProcNum) + 0.5);
        int s = N / p;
        MPI_Send(data_local_c, s * s, MPI_INT, 0, 3, MPI_COMM_WORLD);
        //std::cerr << "C block sent from " << ProcRank << std::endl;
    }

    if (ProcRank == 0)
    {
        if (ad_flag == "lin")
        {
            //std::cerr << "start gaining C" << std::endl;
            for (int i = 1; i < ProcNum; i++)
            {
                MPI_Recv(dataB, N * N, MPI_INT, i, MPI_ANY_TAG, MPI_COMM_WORLD, &Status);
                int start_row = i * p_size;
                int end_row = ((i + 1) * p_size);
                int block_size{ p_size };
                if (i == ProcNum - 1)
                {
                    end_row = N;
                    block_size = N - (i * p_size);
                }
                for (int j = start_row; j < end_row; j++)
                {
                    for (int k = 0; k < N; k++)
                        C[j][k] = B[j][k];
                }
            }
            //std::cerr << "C concated" << std::endl;
        }
        else
        {
            int p = (int)(sqrt(ProcNum) + 0.5);
            int s = N / p;
            int* recv_buf = new int[s * s];
            for (int i = 0; i < s; i++) {
                for (int j = 0; j < s; j++) {
                    C[i][j] = local_c[i][j];
                }
            }
            for (int r = 0; r < p; r++) {
                for (int c = 0; c < p; c++) {
                    int src = r * p + c;
                    if (src == 0) continue;
                    MPI_Recv(recv_buf, s * s, MPI_INT, src, 3, MPI_COMM_WORLD, &Status);
                    for (int i = 0; i < s; i++) {
                        for (int j = 0; j < s; j++) {
                            C[r * s + i][c * s + j] = recv_buf[i * s + j];
                        }
                    }
                }
            }
            delete[] recv_buf;
            //std::cerr << "C assembled for Cannon" << std::endl;
        }



        par_fin_time = MPI_Wtime();
        par_time = par_fin_time - par_st_time;
        std::cerr << C[0][0] << '\n';
        if (res_file.is_open())
        {
            res_file << '4' << ';' << q_threads << ';' << N << ';' << ad_flag << ';' << par_time << std::endl;
        }

        // Никто не утечёт, ничто не потеряется
        /*delete[] B;
        delete[] dataB;
        delete[] A;
        delete[] dataA;
        delete[] C;
        delete[] dataC;
        delete[] Apart;
        delete[] dataApart;
        A = nullptr;
        dataA = nullptr;
        C = nullptr;
        dataC = nullptr;
        B = nullptr;
        dataB = nullptr;
        Apart = nullptr;
        dataApart = nullptr;*/

        res_file.close();
    }

    delete[] B;
    delete[] dataB;
    delete[] A;
    delete[] dataA;
    delete[] C;
    delete[] dataC;
    delete[] Apart;
    delete[] dataApart;
    A = nullptr;
    dataA = nullptr;
    C = nullptr;
    dataC = nullptr;
    B = nullptr;
    dataB = nullptr;
    Apart = nullptr;
    dataApart = nullptr;

    MPI_Finalize();
    return 1;
}