import torch
import numpy as np
from scipy.interpolate import griddata
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from functools import partial


def points_in_rectangle(points, left, right, top, bottom):
    x, y = points[:, 0], points[:, 1]
    within_x = (x >= left) & (x <= right)
    within_y = (y >= bottom) & (y <= top)
    return within_x & within_y


x_min = 0.035
x_max = 0.31
y_min = -0.06
y_max = 0.06

points_in_bigger_rec = partial(points_in_rectangle, left=x_min, right=x_max, bottom=y_min, top=y_max)
points_inside_fn = lambda x: points_in_bigger_rec(x)



def convert_to_numpy(list_of_tensors):
    return [t_.detach().cpu().numpy() if torch.is_tensor(t_) else t_ for t_ in list_of_tensors]

  
# without roll        
def plot_frames_2d_batched(mesh_centers, 
                           true_norms, 
                           pred_norms, 
                           diff_norms, 
                           true_w_noise_norms,
                           resolution, 
                           prediction_titles=None,
                           true_w_noise_titles=None,
                           plot_pts=None, 
                           logify=False, 
                           return_fig=False
                           ):
    batch_size = true_norms.shape[0]
    
    cols = 3
    if true_w_noise_norms is not None:
        cols += 1
    fig, axes = plt.subplots(batch_size, cols, figsize=(24, batch_size*6), squeeze=False)

    # Determine the minimum and maximum values across both datasets
    vmin = min(np.min(true_norms), np.min(pred_norms))
    vmax = max(np.max(true_norms), np.max(pred_norms))

    # Create a normalization instance
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    # Create a custom colormap that makes the masked areas transparent
    cmap_viridis = plt.cm.viridis
    cmap_viridis.set_bad(color='white', alpha=0)  # Set the color for masked values to transparent white

    extent=(x_min, x_max, y_min, y_max)

    # Define the grid resolution
    grid_resolution = (resolution, int(resolution*1.2))
    factor = 2
    x_grid = np.linspace(x_min, x_max, int(grid_resolution[0]*factor))
    y_grid = np.linspace(y_min, y_max, int(grid_resolution[1]*factor))
    x_grid, y_grid = np.meshgrid(x_grid, y_grid)
    grid_points = np.column_stack((x_grid.ravel(), y_grid.ravel()))

    mask = points_inside_fn(grid_points)

    # Step 3: Interpolate values
    non_masked_points = grid_points[mask]
    def get_masked_interpolation(frame):
        interpolated_values = griddata(mesh_centers, frame, non_masked_points, method='linear')
        interpolated_grid = np.full(grid_points.shape[0], np.nan)
        interpolated_grid[mask] = interpolated_values
        res = interpolated_grid.reshape(x_grid.shape)
        return res
    
    for idx in range(batch_size):
        masked_true = get_masked_interpolation(true_norms[idx])
        masked_pred = get_masked_interpolation(pred_norms[idx])
        masked_diff = get_masked_interpolation(diff_norms[idx])
        masked_true_w_noise = None
        if true_w_noise_norms is not None:
            masked_true_w_noise = get_masked_interpolation(true_w_noise_norms[idx])
        
        # START PLOTTING

        cur_col = 0

        # Plot the true data with the custom colormap
        sc_true = axes[idx, cur_col].imshow(masked_true, cmap=cmap_viridis, origin='lower', extent=extent, norm=norm)
        axes[idx, cur_col].set_title('True')
        cur_col += 1
        
        # Plot the true data with noise if present
        if true_w_noise_norms is not None:
            sc_true = axes[idx, cur_col].imshow(masked_true_w_noise, cmap=cmap_viridis, origin='lower', extent=extent, norm=norm)
            if true_w_noise_titles is None:
                axes[idx, cur_col].set_title('True')
            else:
                axes[idx, cur_col].set_title(true_w_noise_titles[idx])
            cur_col += 1
        
        # Plot the predicted data with the custom colormap
        sc_pred = axes[idx, cur_col].imshow(masked_pred, cmap=cmap_viridis, origin='lower', extent=extent, norm=norm)
        if prediction_titles is None:
            axes[idx, cur_col].set_title('Predicted')
        else:
            axes[idx, cur_col].set_title(prediction_titles[idx])
        cur_col += 1

        # Apply logarithmic scaling if logify is True
        if logify:
            sc_true.set_norm(mcolors.LogNorm(vmin=max(vmin, 1e-10), vmax=vmax))
            sc_pred.set_norm(mcolors.LogNorm(vmin=max(vmin, 1e-10), vmax=vmax))


        # Create a single colorbar for the first two plots
        cbar = fig.colorbar(sc_pred, ax=axes[idx, :cur_col], orientation='vertical', fraction=0.015, pad=0.05)
        cbar.set_label('norm(u)')

        ## diff

        # Create a custom colormap for the difference plot
        cmap_diff = plt.cm.bwr
        cmap_diff.set_bad(color='white', alpha=0)  # Set the color for masked values to transparent white

        # Plot the difference with the custom colormap
        sc_diff = axes[idx, cur_col].imshow(masked_diff, cmap=cmap_diff, origin='lower', extent=extent)
        axes[idx, cur_col].set_title('Difference')

        # Create a separate colorbar for the difference plot
        cbar_diff = fig.colorbar(sc_diff, ax=axes[idx, cur_col], orientation='vertical', fraction=0.015, pad=0.05)
        cbar_diff.set_label('Difference')
        
        if plot_pts is not None:
            plot_pts_i = plot_pts[idx]
            for i, ax in enumerate(axes.flatten()):
                ax.scatter(plot_pts_i[:,0], plot_pts_i[:,1], marker='x', alpha=0.2)

    if return_fig:
        return fig
    
    plt.show()

