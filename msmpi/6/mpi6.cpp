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
    par_st_time = MPI_Wtime();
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

    int blockSize = N / sqrt((double)ProcNum);
    int** localA = new int* [blockSize];
    int* dataLocalA = new int[blockSize * blockSize];
    for (int i = 0; i < blockSize; i++) {
        localA[i] = &dataLocalA[i * blockSize];
    }

    int** localB = new int* [blockSize];
    int* dataLocalB = new int[blockSize * blockSize];
    for (int i = 0; i < blockSize; i++) {
        localB[i] = &dataLocalB[i * blockSize];
    }
    int gridSize = static_cast<int>(sqrt(ProcNum));

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            C[i][j] = 0;
        }
    }


    MPI_Status Status;

    if (ProcRank == (ProcNum - 1) and ad_flag == "lin")
    {
        B = new int* [N];

        dataB = new int[N * N];

        for (int i = 0; i < N; i++) {
            B[i] = &dataB[i * N];
        }
        std::ifstream matrix_file_2;
        matrix_file_2.open("A:/educ/supercomp/openmp/x64/Debug/matrix" + std::to_string(N) + "random.mx");
        if (!matrix_file_2.is_open()) std::cout << 13 << std::endl;
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                matrix_file_2 >> B[i][j];

        matrix_file_2.close();
        std::cerr << "В loaded on n-1" << std::endl;
    }
    MPI_Barrier(MPI_COMM_WORLD);
    if (ProcNum != 1 and ad_flag == "lin")
    {
        std::cerr << "Broadcasting B" << std::endl;
        MPI_Bcast(dataB, N * N, MPI_INT, ProcNum - 1, MPI_COMM_WORLD);
        std::cerr << "В broadcasted" << std::endl;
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
        std::cerr << "A loaded" << std::endl;
        if (ad_flag == "lin")
        {
            // Тут был код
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
            std::cerr << "В loaded on 0" << std::endl;
        }


        if (ad_flag == "lin")
        {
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

                std::cerr << "A divided for " << i << std::endl;
                MPI_Send(dataApart, N * block_size, MPI_INT, i, 'a', MPI_COMM_WORLD);
                std::cerr << "A sent" << std::endl;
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
            std::cerr << C[0][0] << "C calculated on 0" << std::endl;
        }
        else
        {
            std::cerr << "Cannon started\n";
            for (int i = 0; i < gridSize; i++) {
                for (int j = 0; j < gridSize; j++) {
                    int rank = i * gridSize + j;
                    int startRow = i * blockSize;
                    int startCol = j * blockSize;

                    for (int x = 0; x < blockSize; x++) {
                        for (int y = 0; y < blockSize; y++) {
                            localA[x][y] = A[startRow + x][startCol + y];
                        }
                    }
                    std::cerr << "Sending A\n";
                    if (rank != ProcRank) MPI_Send(localA[0], blockSize * blockSize, MPI_INT, rank, 0, MPI_COMM_WORLD);
                }
            }
            std::cerr << "All A sent\n";

            for (int i = 0; i < gridSize; i++) {
                for (int j = 0; j < gridSize; j++) {
                    int rank = i * gridSize + j;
                    int startRow = i * blockSize;
                    int startCol = j * blockSize;

                    for (int x = 0; x < blockSize; x++) {
                        for (int y = 0; y < blockSize; y++) {
                            localB[x][y] = B[startRow + x][startCol + y];
                        }
                    }
                    if (rank != ProcRank) MPI_Send(localB[0], blockSize * blockSize, MPI_INT, rank, 1, MPI_COMM_WORLD);
                }
            }
            std::cerr << "All B sent\n";

            for (int x = 0; x < blockSize; x++) {
                for (int y = 0; y < blockSize; y++) {
                    for (int z = 0; z < blockSize; z++) {
                        C[x][y] += localA[x][z] * localB[z][y];
                    }
                }
            }
            std::cerr << "C on 0 calculated\n";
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
            //std::cerr << "Waiting A on others" << std::endl;
            MPI_Recv(dataApart, block_size * N, MPI_INT, 0, MPI_ANY_TAG, MPI_COMM_WORLD, &Status);
            std::cerr << "A got on others" << std::endl;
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
            std::cerr << "C sent from others" << std::endl;
        }

        // Просто разделитель ленты и 
        // блоков. Так красивее.

        else if (ad_flag == "can")
        {
            MPI_Recv(localA[0], blockSize * blockSize, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(localB[0], blockSize * blockSize, MPI_INT, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);


            for (int step = 0; step < gridSize; step++) {
                // Определение соседних процессов
                int nextRankA = (ProcRank + gridSize) % ProcNum;
                int prevRankB = (ProcRank - gridSize + ProcNum) % ProcNum;

                // Выполняем локальное умножение блоков
                for (int x = 0; x < blockSize; x++) {
                    for (int y = 0; y < blockSize; y++) {
                        for (int z = 0; z < blockSize; z++) {
                            C[(ProcRank / gridSize) * blockSize + x][(ProcRank % gridSize) * blockSize + y] += localA[x][z] * localB[z][y];
                        }
                    }
                }

                // Отдельно отправляем текущий блок A дальше
                MPI_Send(localA[0], blockSize * blockSize, MPI_INT, nextRankA, 0, MPI_COMM_WORLD);

                // Прочитываем следующий блок A
                MPI_Recv(localA[0], blockSize * blockSize, MPI_INT, prevRankB, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

                // Отдельно отправляем текущий блок B дальше
                MPI_Send(localB[0], blockSize * blockSize, MPI_INT, nextRankA, 1, MPI_COMM_WORLD);

                // Прочитываем следующий блок B
                MPI_Recv(localB[0], blockSize * blockSize, MPI_INT, prevRankB, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
        }

        else
        {
            std::cerr << "recieving A, B\n";
            MPI_Recv(localA[0], blockSize * blockSize, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(localB[0], blockSize * blockSize, MPI_INT, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            // Циклическое перемещение блоков и расчет произведения
            for (int step = 0; step < gridSize; step++) {
                if (step == 0) std::cerr << ProcRank << " start\n";
                // Перемещаем локальные блоки
                int nextRankA = (ProcRank + gridSize) % ProcNum;
                int prevRankB = (ProcRank - gridSize + ProcNum) % ProcNum;
                if (step == gridSize or step == gridSize - 1) std::cerr << ProcRank << " finish\n";
                // Передача текущих блоков дальше
                MPI_Sendrecv_replace(localA[0], blockSize * blockSize, MPI_INT, nextRankA, 0,
                    prevRankB, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Sendrecv_replace(localB[0], blockSize * blockSize, MPI_INT, nextRankA, 1,
                    prevRankB, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                if (step == gridSize or step == gridSize - 1) std::cerr << ProcRank << " std\n";
                // Локальное произведение
                for (int x = 0; x < blockSize; x++) {
                    for (int y = 0; y < blockSize; y++) {
                        for (int z = 0; z < blockSize; z++) {
                            C[(ProcRank / gridSize) * blockSize + x][(ProcRank % gridSize) * blockSize + y] += localA[x][z] * localB[z][y];
                        }
                    }
                }
                if (step == gridSize or step == gridSize - 1) std::cerr << ProcRank << "find\n";
            }
            std::cerr << ProcRank << " Sending C to 0\n";
            MPI_Send(C[(ProcRank / gridSize) * blockSize + (ProcRank % gridSize)], blockSize * blockSize, MPI_INT, 0, 2, MPI_COMM_WORLD);
            std::cerr << ProcRank << " Sent C to 0\n";
        }
    }

    if (ProcRank == 0)
    {
        if (ad_flag == "lin")
        {
            std::cerr << "start gaining C" << std::endl;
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
            std::cerr << "C concated" << std::endl;
        }
        else
        {
            for (int i = 0; i < gridSize; i++) {
                for (int j = 0; j < gridSize; j++) {
                    int rank = i * gridSize + j;
                    if (rank > 0) {
                        MPI_Recv(C[i * blockSize], blockSize * blockSize, MPI_INT, MPI_ANY_SOURCE, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    }
                }
            }
        }



        par_fin_time = MPI_Wtime();
        par_time = par_fin_time - par_st_time;

        if (res_file.is_open())
        {
            res_file << '3' << ';' << q_threads << ';' << N << ';' << par_time << std::endl;
        }

        // Никто не утечёт, ничто не потеряется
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

        res_file.close();
    }
    else {
        MPI_Send(C[(ProcRank / gridSize) * blockSize], blockSize * blockSize, MPI_INT, 0, 2, MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return 1;
}