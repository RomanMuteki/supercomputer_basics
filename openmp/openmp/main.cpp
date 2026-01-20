#include <iostream>
#include <sstream>
#include <vector>
#include <random>
#include <omp.h>
#include <string>
#include <fstream>
#include <math.h>
#include <cstdlib>

int main(int argc, char *argv[]) {
	unsigned int task_num = std::atoi(argv[1]);
	unsigned int q_threads = std::atoi(argv[2]);

	//std::cout << "task num:";
	//std::cin >> task_num;

	//std::cout << "Threads:";
	//std::cin >> q_threads;

	long problem_size;
	std::string ad_flag = "";

	std::fstream res_file;
	res_file.open("A:/educ/supercomp/openmp/x64/Debug/results.txt", std::ios::app);
	
	std::mt19937_64 engine(42);
	unsigned long gen_min_val = 0;
	unsigned long gen_max_val = 4294967295UL;
	std::random_device rd;

	long double par_st_time, par_fin_time, par_time;

	if (task_num == 1) {
		char do_reduction = std::atoi(argv[3]);
		static long vector_size[3] { 200000, 2000000, 20000000 };
		for (int i = 0; i < 3; i++)
		{
			problem_size = vector_size[i];
			std::vector<unsigned long> victim(vector_size[i]);
			#pragma omp parallel num_threads(12)
			{
				std::mt19937_64 thread_engine(engine);
				std::uniform_int_distribution<unsigned long> distribution(gen_min_val, gen_max_val);
				#pragma omp for
				for (long i = 0; i < static_cast<long>(victim.size()); ++i)
				{
					victim[i] = distribution(thread_engine);
				}
			}

			unsigned long max_victim{ 0 };
			unsigned long local_maxim{ 0 };
			std::vector<unsigned long> potent_max;

			local_maxim = 0;
			potent_max.clear();
			max_victim = 0;
			par_st_time = omp_get_wtime();

			if (do_reduction == 'n')
			{
				#pragma omp parallel num_threads(q_threads) shared(victim, max_victim) private(local_maxim)
				{
					#pragma omp for
					for (long q = 0; q < static_cast<long>(victim.size()); q++)
					{
						if (victim[q] > local_maxim)
						{
							local_maxim = victim[q];
						}
					}
					#pragma omp critical
					potent_max.push_back(local_maxim);
				}
			for (unsigned long n : potent_max)
			{
				if (n > max_victim) max_victim = n;
			}
			}
			else
			{
				#pragma omp parallel num_threads(q_threads) shared(victim)
				{
					#pragma omp for reduction(max:max_victim)
					for (long q = 0; q < static_cast<long>(victim.size()); q++)
					{
						if (victim[q] > max_victim)
						{
							max_victim = victim[q];
						}
					}
				}
			}

			par_fin_time = omp_get_wtime();
			par_time = par_fin_time - par_st_time;

			ad_flag = (do_reduction == 'n') ? "0" : "1";

			if (res_file.is_open())
			{
				res_file << task_num << ';' << max_victim << ';' << q_threads << ';' << problem_size << ';' << ad_flag << ';' << par_time << ';' << std::endl;
			}
		}
	}

	else if (task_num == 2) {
		static long vector_size[3]{ 200000, 2000000, 30000000 };
		for (int i = 0; i < 3; i++)
		{
			problem_size = vector_size[i];
			std::vector<unsigned long> x1(vector_size[i]);
			std::vector<unsigned long> x2(vector_size[i]);
			gen_max_val = 65535;
			#pragma omp parallel num_threads(12)
			{
				std::mt19937_64 thread_engine(engine);
				std::uniform_int_distribution<unsigned long> distribution(gen_min_val, gen_max_val);
				#pragma omp for
				for (long i = 0; i < static_cast<long>(x1.size()); ++i)
				{
					x1[i] = distribution(thread_engine);
				}
				#pragma omp for
				for (long i = 0; i < static_cast<long>(x2.size()); ++i)
				{
					x2[i] = distribution(thread_engine);
				}
			}

			unsigned long scalar_product{ 0 };
			unsigned long local_dot_product;
			scalar_product = 0;
			local_dot_product = 0;
			
			par_st_time = omp_get_wtime();

			#pragma omp parallel num_threads(q_threads) shared(x1, x2, scalar_product) private(local_dot_product) 
			{
				local_dot_product = 0;
				#pragma omp for schedule(static)
				for (long q = 0; q < static_cast<long>(x1.size()); q++)
				{
					local_dot_product += x1[q] * x2[q];
				}

				#pragma omp critical
				scalar_product += local_dot_product;
			}
			
			par_fin_time = omp_get_wtime();
			par_time = par_fin_time - par_st_time;

			if (res_file.is_open())
			{
				res_file << task_num << ';' << scalar_product << ';' << q_threads << ';' << problem_size << ';' << ad_flag << ';' << par_time << ';' << std::endl;
			}
		}
	}

	else if (task_num == 3) {
		long double a = 1.0;
		long double b = 15.0;
		//3x^2 + 2x - 1/x - cos(x)
		static long parts_number[3]{ 200000, 2000000, 20000000 };
		for (int i = 0; i < 3; i++)
		{
			problem_size = parts_number[i];
			long double segment_size = (b - a) / problem_size;
			long double integral{ 0 };
			long double local_sum{ 0 };

			long double xi{ 0.0 };
			long double fxi{ 0.0 };

			par_st_time = omp_get_wtime();
			#pragma omp parallel num_threads(q_threads) shared(problem_size, segment_size) private(local_sum, xi, fxi)
			local_sum = 0;
			{
				#pragma omp for schedule(static)
				for (int i = 0; i < problem_size; i++)
				{
					xi = a + segment_size * i;
					fxi = (3 * xi * xi) + (2 * xi) - (1 / xi) - cos(xi) * sin(3 * xi) - sqrt(2 * xi + tan(xi) * pow(4, (xi / 2)));
					local_sum += fxi * segment_size;
				}
				#pragma omp atomic
				integral += local_sum;
			}
			par_fin_time = omp_get_wtime();
			par_time = par_fin_time - par_st_time;

			if (res_file.is_open())
			{
				res_file << task_num << ';' << integral << ';' << q_threads << ';' << problem_size << ';' << ad_flag << ';' << par_time << ';' << std::endl;
			}
		}
	}

	else if (task_num == 4) {
		static long mat_size[3]{ 800, 1600, 3200 };
		for (int w = 0; w < 3; w++)
		{
			std::ifstream matrix_file;
			matrix_file.open("A:/educ/supercomp/openmp/x64/Debug/matrix" + std::to_string(mat_size[w]) + ".mx");
			if (!matrix_file.is_open()) return 13;

			int N = mat_size[w];
			int M = mat_size[w];
			std::vector<std::vector<int>> matrix(N, std::vector<int>(M));

			for (int i = 0; i < N; ++i)
				for (int j = 0; j < M; ++j)
					matrix_file >> matrix[i][j];

			matrix_file.close();
			std::vector<int> row_mins(N);
			int current_min{65537}, max_of_mins{ 0 };

			par_st_time = omp_get_wtime();
			
			#pragma omp parallel num_threads(q_threads) shared(row_mins, matrix) private(current_min)
			{
				#pragma omp for
				for (int i = 0; i < N; i++)
				{
					current_min = 65537;
					for (int j = 0; j < N; j++)
						if (current_min > matrix[i][j]) current_min = matrix[i][j];
					row_mins[i] = current_min;
				}
			}
			for (int n : row_mins)
			{
				if (n > max_of_mins) max_of_mins = n;
			}
			par_fin_time = omp_get_wtime();
			par_time = par_fin_time - par_st_time;

			if (res_file.is_open())
			{
				res_file << task_num << ';' << max_of_mins << ';' << q_threads << ';' << mat_size[w] << ';' << ad_flag << ';' << par_time << ';' << std::endl;
			}
		}
	}

	else if (task_num == 5) {
		static long mat_size[3]{ 800, 1600, 3200 };
		std::string mtype = argv[3];
		ad_flag = mtype;
		std::string sc_type = argv[4];

			for (int w = 0; w < 3; w++)
			{
				std::ifstream matrix_file;
				matrix_file.open("A:/educ/supercomp/openmp/x64/Debug/matrix" + std::to_string(mat_size[w]) + mtype + ".mx");
				if (!matrix_file.is_open()) return 13;

				int N = mat_size[w];
				int M = mat_size[w];
				std::vector<std::vector<int>> matrix(N, std::vector<int>(M));

				for (int i = 0; i < N; ++i)
					for (int j = 0; j < M; ++j)
						matrix_file >> matrix[i][j];

				matrix_file.close();
				std::vector<int> row_mins(N);
				int current_min{ 65537 }, max_of_mins{ 0 };

				par_st_time = omp_get_wtime();

				#pragma omp parallel num_threads(q_threads) shared(row_mins, matrix) private(current_min)
				{
					if (sc_type == "static") {
						#pragma omp for schedule(static)
						for (int i = 0; i < N; i++)
						{
							current_min = 65537;
							for (int j = 0; j < N; j++)
								if (current_min > matrix[i][j]) current_min = matrix[i][j];
							row_mins[i] = current_min;
						}
					}
					else if (sc_type == "dynamic") {
						#pragma omp for schedule(dynamic)
						for (int i = 0; i < N; i++)
						{
							current_min = 65537;
							for (int j = i; j < N; j++)
								if (current_min > matrix[i][j]) current_min = matrix[i][j];
							row_mins[i] = current_min;
						}
					}
					else {
						#pragma omp for schedule(guided)
						for (int i = 0; i < N; i++)
						{
							current_min = 65537;
							for (int j = 0; j < N; j++)
								if (current_min > matrix[i][j]) current_min = matrix[i][j];
								if (current_min == 0) { break; }
							row_mins[i] = current_min;
						}
					}
				}
				for (int n : row_mins)
				{
					if (n > max_of_mins) max_of_mins = n;
				}
				par_fin_time = omp_get_wtime();
				par_time = par_fin_time - par_st_time;

				if (res_file.is_open())
				{
					res_file << task_num << ';' << max_of_mins << ';' << q_threads << ';' << mat_size[w] << ';' << ad_flag+ ' ' + sc_type << ';' << par_time << ';' << std::endl;
				}
			}
	}

	else if (task_num == 6) {
		std::string sc_type = argv[4];
		int ch_size = std::atoi(argv[3]);

		static int a = 2000000;
		
		std::vector<int> prosecutor(a);
		std::uniform_int_distribution<int> distribution(-65536, 65536);
		for (int i = 0; i < a; ++i)
		{
			prosecutor[i] = distribution(engine);
		}

		long long local_sum{};
		long long sum_of_sums{0};

		par_st_time = omp_get_wtime();

		#pragma omp parallel num_threads(q_threads) shared(prosecutor, sum_of_sums) private(local_sum)
		{
			std::mt19937_64 thread_engine(rd() + omp_get_thread_num());
			local_sum = 0;
			if (sc_type == "static") {
				#pragma omp for schedule(static, ch_size)
				for (int i = 0; i < a; i++)
				{
					local_sum += prosecutor[i];

					if ((i % 43) == 0) { local_sum += distribution(thread_engine); }
					else if ((i % 19) == 0) { local_sum *= (distribution(thread_engine) - 11); }
					else if ((i % 101) == 0) { local_sum = 13 * distribution(thread_engine) - distribution(thread_engine) + distribution(thread_engine); }
				}
			}
			else if (sc_type == "dynamic") {
				#pragma omp for schedule(dynamic, ch_size)
				for (int i = 0; i < a; i++)
				{
					local_sum += prosecutor[i];

					if ((i % 43) == 0) { local_sum += distribution(thread_engine); }
					else if ((i % 19) == 0) { local_sum *= (distribution(thread_engine) - 11); }
					else if ((i % 101) == 0) { local_sum = 13 * distribution(thread_engine) - distribution(thread_engine) + distribution(thread_engine); }
				}
			}
			else if (sc_type == "guided") {
				#pragma omp for schedule(guided, ch_size)
				for (int i = 0; i < a; i++)
				{
					local_sum += prosecutor[i];

					if ((i % 43) == 0) { local_sum += distribution(thread_engine); }
					else if ((i % 19) == 0) { local_sum *= (distribution(thread_engine) - 11); }
					else if ((i % 101) == 0) { local_sum = 13 * distribution(thread_engine) - distribution(thread_engine) + distribution(thread_engine); }
				}
			}
			/*else {
				#pragma omp for
				for (int i = 0; i < a; i++)
				{
					local_sum += prosecutor[i];

					if ((i % 43) == 0) { local_sum += distribution(thread_engine); }
					else if ((i % 19) == 0) { local_sum *= (distribution(thread_engine) - 11); }
					else if ((i % 101) == 0) { local_sum = 13 * distribution(thread_engine) - distribution(thread_engine) + distribution(thread_engine); }
				}
			}*/
			#pragma omp atomic
			sum_of_sums += local_sum;
		}

		par_fin_time = omp_get_wtime();
		par_time = par_fin_time - par_st_time;

		if (res_file.is_open())
		{
			res_file << task_num << ';' << sum_of_sums << ';' << q_threads << ';' << std::to_string(ch_size) + ' ' + sc_type << ';' << par_time << ';' << std::endl;
		}
	}

	else if (task_num == 7) {
		static long vector_size[3]{ 200000, 2000000, 30000000 };
		std::string rezhim = argv[3];
		ad_flag = rezhim;
		for (int i = 0; i < 3; i++)
		{
			problem_size = vector_size[i];
			std::vector<unsigned long> x1(vector_size[i]);
			std::vector<unsigned long> x2(vector_size[i]);
			gen_max_val = 65535;
			#pragma omp parallel num_threads(12)
			{
				std::mt19937_64 thread_engine(engine);
				std::uniform_int_distribution<unsigned long> distribution(gen_min_val, gen_max_val);
				#pragma omp for
				for (long i = 0; i < static_cast<long>(x1.size()); ++i)
				{
					x1[i] = distribution(thread_engine);
				}
				#pragma omp for
				for (long i = 0; i < static_cast<long>(x2.size()); ++i)
				{
					x2[i] = distribution(thread_engine);
				}
			}

			unsigned long scalar_product{ 0 };
			unsigned long local_dot_product;
			scalar_product = 0;
			local_dot_product = 0;
			
			par_st_time = omp_get_wtime();

			if (rezhim == "st_red") 
			{
				#pragma omp parallel num_threads(q_threads) shared(x1, x2)
				{
					#pragma omp for reduction(+:scalar_product)
					for (long q = 0; q < static_cast<long>(x1.size()); q++)
					{
						scalar_product += x1[q] * x2[q];
					}
				}
			}
			else if (rezhim == "crit")
			{
				#pragma omp parallel num_threads(q_threads) shared(x1, x2, scalar_product) private(local_dot_product) 
				{
					local_dot_product = 0;
					#pragma omp for schedule(static)
					for (long q = 0; q < static_cast<long>(x1.size()); q++)
					{
						local_dot_product += x1[q] * x2[q];
					}

					#pragma omp critical
					scalar_product += local_dot_product;
				}
			}
			else if (rezhim == "atom")
			{
				#pragma omp parallel num_threads(q_threads) shared(x1, x2, scalar_product) private(local_dot_product) 
				{
					local_dot_product = 0;
					#pragma omp for schedule(static)
					for (long q = 0; q < static_cast<long>(x1.size()); q++)
					{
						local_dot_product += x1[q] * x2[q];
					}

					#pragma omp atomic
					scalar_product += local_dot_product;
				}
			}
			else if (rezhim == "lock")
			{
				omp_lock_t lock1;
				omp_init_lock(&lock1);
				#pragma omp parallel num_threads(q_threads) shared(x1, x2, scalar_product) private(local_dot_product) 
				{
					local_dot_product = 0;
					#pragma omp for schedule(static)
					for (long q = 0; q < static_cast<long>(x1.size()); q++)
					{
						local_dot_product += x1[q] * x2[q];
					}

					omp_set_lock(&lock1);
					scalar_product += local_dot_product;
					omp_unset_lock(&lock1);
				}
			}
			
			par_fin_time = omp_get_wtime();
			par_time = par_fin_time - par_st_time;
			if (res_file.is_open())
			{
				res_file << task_num << ';' << scalar_product << ';' << q_threads << ';' << problem_size << ';' << ad_flag << ';' << par_time << ';' << std::endl;
			}
		}
	}

	else if (task_num == 8) 
	{
		static long mat_size[3]{ 800, 1600, 3200 };
		omp_set_max_active_levels(2);
		for (int w = 0; w < 3; w++)
		{
			std::ifstream matrix_file;
			matrix_file.open("A:/educ/supercomp/openmp/x64/Debug/matrix" + std::to_string(mat_size[w]) + ".mx");
			if (!matrix_file.is_open()) return 13;

			int N = mat_size[w];
			int M = mat_size[w];
			std::vector<std::vector<int>> matrix(N, std::vector<int>(M));
			/*for (int i = 0; i < N; ++i)
			{
				//std::cout << i << ' ';
				for (int j = 0; j < M; ++j)
					matrix_file >> matrix[i][j];
			}

			matrix_file.close();
			//std::cout << "Zakril" << std::endl;
			long dot_product = 0;
			for (int i = 0; i < (N - 1); i += 2)
			{
				for (int j = 0; j < M; ++j)
				{
					dot_product += matrix[i][j] * matrix[i + 1][j];
				}
				//std::cout << i << ' ';
			}*/
			bool ready = false;
			unsigned long scalar_product{ 0 };
			
			int uploaded{ 0 };

			par_st_time = omp_get_wtime();

			#pragma omp parallel shared(matrix, ready, scalar_product, uploaded)
			{
				#pragma omp sections
				{
					#pragma omp section
					{
						for (int i = 0; i < N; i++)
						{
							for (int j = 0; j < M; j++)
								matrix_file >> matrix[i][j];

							//std::cout << 'f' << i << ' ';
							#pragma omp flush
							uploaded = i;
							#pragma omp flush(uploaded)
						}
						#pragma omp flush
						ready = true;
						#pragma omp flush(ready)
						matrix_file.close();
					}
					#pragma omp section
					{
						for (int i = 0; i < (N - 1); i += 2)
						{
							while (true)
							{
								#pragma omp flush
								if (ready or uploaded > (i + 2)) { break; }
							}
							scalar_product = 0;
							unsigned long local_dot_product{ 0 };
							#pragma omp parallel num_threads(q_threads - 1) shared(matrix, scalar_product) private(local_dot_product)
							{
								#pragma omp for ordered schedule(static)
								for (int j = 0; j < M; ++j)
								{
									local_dot_product += matrix[i][j] * matrix[i + 1][j];
								}
								//std::cout << 's' << i << ' ';
								#pragma omp atomic
								scalar_product += local_dot_product;
							}
						}
					}
				}
			}
			par_fin_time = omp_get_wtime();
			if (res_file.is_open())
			{
				res_file << task_num << ';' << q_threads << ';' << mat_size[w] << ';' << par_fin_time - par_st_time << std::endl;
			}
		}
	}

	else if (task_num == 9) {
		omp_set_max_active_levels(2);
		unsigned int n_threads = std::atoi(argv[3]);
		static long mat_size[3]{ 800, 1600, 3200 };
		for (int w = 0; w < 3; w++)
		{
			std::ifstream matrix_file;
			matrix_file.open("A:/educ/supercomp/openmp/x64/Debug/matrix" + std::to_string(mat_size[w]) + ".mx");
			if (!matrix_file.is_open()) return 13;

			int N = mat_size[w];
			int M = mat_size[w];
			std::vector<std::vector<int>> matrix(N, std::vector<int>(M));

			for (int i = 0; i < N; ++i)
				for (int j = 0; j < M; ++j)
					matrix_file >> matrix[i][j];

			matrix_file.close();
			std::vector<int> row_mins(N);
			int current_min{65537}, max_of_mins{ 0 };

			par_st_time = omp_get_wtime();
			
			#pragma omp parallel num_threads(q_threads) shared(row_mins, matrix)
			{
				#pragma omp for 
				for (int i = 0; i < N; i++)
				{
					current_min = 65537;
					#pragma omp parallel for num_threads(n_threads) \
                                reduction(min:current_min)
					for (int j = 0; j < N; j++)
					{
						if (matrix[i][j] < current_min)
							current_min = matrix[i][j];
					}
					row_mins[i] = current_min;

				}
			}
			for (int n : row_mins)
			{
				if (n > max_of_mins) max_of_mins = n;
			}
			par_fin_time = omp_get_wtime();
			par_time = par_fin_time - par_st_time;

			if (res_file.is_open())
			{
				res_file << task_num << ';' << q_threads << ';' << n_threads << ';' << mat_size[w] << ';' << par_time << ';' << std::endl;
			}
		}
	}
	
	else if (task_num == 10)
	{
		static long mat_size[3]{ 800, 1600, 3200 };
		omp_set_max_active_levels(2);
		for (int w = 0; w < 3; w++)
		{
			std::ifstream matrix_file;
			matrix_file.open("A:/educ/supercomp/openmp/x64/Debug/matrix" + std::to_string(mat_size[w]) + ".mx");
			if (!matrix_file.is_open()) return 13;

			int N = mat_size[w];
			int M = mat_size[w];
			std::vector<std::vector<int>> matrix(N, std::vector<int>(M));
			bool ready = false;
			unsigned long scalar_product{ 0 };

			par_st_time = omp_get_wtime();

			#pragma omp parallel shared(matrix, ready, scalar_product)
			{
				#pragma omp sections
				{
					#pragma omp section
					{
						for (int i = 0; i < N; i++)
						{
							for (int j = 0; j < M; j++)
								matrix_file >> matrix[i][j];

							//std::cout << 'f' << i << ' ';
						}
						#pragma omp flush
						ready = true;
						#pragma omp flush(ready)
						matrix_file.close();
					}
					#pragma omp section
					{
						while (true)
						{
						#pragma omp flush(ready)
							if (ready) break;
						}
						scalar_product = 0;
						unsigned long local_dot_product{ 0 };

						#pragma omp parallel for ordered num_threads(q_threads-1) schedule(static) shared(matrix, scalar_product) private(local_dot_product) 
						for (int i = 0; i < (N - 1); i += 2)
						{
							for (int j = 0; j < M; ++j)
							{
								local_dot_product += matrix[i][j] * matrix[i + 1][j];
								
							}
							//std::cout << 's' << i << ' ';
							
						}
						#pragma omp atomic
						scalar_product += local_dot_product;
					}
				}
			}
			par_fin_time = omp_get_wtime();
			if (res_file.is_open())
			{
				res_file << task_num << ';' << q_threads << ';' << mat_size[w] << ';' << par_fin_time - par_st_time << std::endl;
			}
		}
	}
	res_file.close();
}