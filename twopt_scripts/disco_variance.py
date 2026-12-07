import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from correlator_tools import CorrelatorTools
import disco_twopt as disconnected
plt.close('all')


def main():
    """Finding variance of one timestep, plotting it against number of sources."""
    corr = CorrelatorTools(a = 0.1141, K = 1000, L = 16)

    # Numbers of sources and timestep to look at
    n_list = [2, 4, 8, 16, 32, 64]
    timestep = 15

    # Disconnected results
    (all_t, all_db_mean, all_db_err, all_db_samples,
            all_db_split_mean, all_db_split_err, all_db_split_samples,
            all_n_means, all_n_errors, all_n_split_means, all_n_split_errors) = disconnected.main()

    # Errors for the 'll' flavour only, one error array for each number of sources
    errors_ss = all_n_split_errors[0]

    variances = []

    for error in errors_ss:

        # Variance at this timestep is error squared
        variance = error[timestep]**2
        variances.append(variance)

    # Plot variance against number of sources
    n_array = np.array(n_list)

    plt.figure()
    plt.loglog(n_array, variances, 'o-', label='vacuum subtracted')
    plt.loglog(n_array, variances[0] * (2 / n_array), label='1/n')
    plt.loglog(n_array, variances[0] * (2 / n_array)**2, label='1/n^2')
    plt.xlabel('Number of sources, N')
    plt.ylabel('Variance at t = ' + str(timestep))
    plt.legend()
    plt.savefig('Disco_Variance5.png')
    plt.close()


if __name__ == "__main__":
    main()