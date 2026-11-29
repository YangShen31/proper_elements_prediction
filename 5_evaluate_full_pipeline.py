# %%
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import rebound as rb
import assist
import xgboost as xgb
from sklearn.neighbors import NearestNeighbors

from linear_theory import linear_theory_prediction, make_simpler_secular_theory
from utils import ecliptic_to_icrf, icrf_to_ecliptic, ecliptic_xyz_to_elements, UNIT_CONVER, epoch as nesvorny_epoch, sun_sim

from tqdm import tqdm

import assist
# %%
# Load epehemeris files for ASSIST
ephem = assist.Ephem("data/assist/linux_m13000p17000.441", "data/assist/sb441-n16.bsp")
# %%
def read_family_file(file_path):
		return pd.read_csv(
			file_path,
			header=None,
			names=['a', 'prope', 'propsini', 'g', 's', 'H', 'NumOpps', 'PackedName', 'UnpackedName']
		)

def query_asteroids_at_epoch(des, epoch):
	# Query horizons to get the position of each asteroid
	df1 = []
	for d in des:
		sim = rb.Simulation()
		sim.add(d, date = "JD%f"%epoch)
		p = sim.particles[-1]
		df1.append({
			"Des'n": d,
			"epoch": epoch,
			"x": p.x, 
			"y": p.y, 
			"z": p.z, 
			"vx": p.vx, 
			"vy": p.vy, 
			"vz": p.vz
		})

	# the list of asteroids we want to identify the families of (in J2000 ecliptic)
	df_e = pd.DataFrame(df1)
	return df_e

def integrate_asterods_to_nesvorny_epoch(df_e, epoch):
	# Use Assist to integrate asteroids back to JD2460200.5

	# Lists to store calculated osculating orbital elements
	a_list = []
	e_list = []
	inc_list = []
	Omega_list = []
	omega_list = []

	# Calculate osculating elements for all asteroids at the nesvorny epoch
	total_integration_time = 0
	for i in range(len(df_e)):
		ast = df_e.iloc[i]

		### Convert orbital elements in xyz, vxyz ###
		sim = rb.Simulation()
		sim.add("Sun", date = "JD%f"%ast["epoch"])
		sim.add(x = ast["x"].item(),
				y = ast["y"].item(),
				z = ast["z"].item(),
				vx = ast["vx"].item()/UNIT_CONVER,
				vy = ast["vy"].item()/UNIT_CONVER,
				vz = ast["vz"].item()/UNIT_CONVER)
		p = sim.particles[1]
		# Rotate to icrf
		p = ecliptic_to_icrf(p)
		
		### Use ASSIST to integrate backwards to Nesvorny epoch ###
		start_t = time.process_time()
		# Setup sim
		sim_a = rb.Simulation()
		ex = assist.Extras(sim_a, ephem)
		ex.gr_eih_sources = 11
		sim_a.ri_ias15.adaptive_mode = 2
		sim_a.exit_max_distance = 50.0
		sim_a.t = epoch - ephem.jd_ref

		# Add particle
		sim_a.add(p, plane="frame")

		# Integrate
		ex.integrate_or_interpolate(nesvorny_epoch - ephem.jd_ref)
		
		# Retrieve the orbital elements
		p = sim_a.particles[-1]
		p = icrf_to_ecliptic(p)
		p.vxyz = np.array(p.vxyz) * UNIT_CONVER
		orbit = ecliptic_xyz_to_elements(p, sun_sim.particles[0])
		
		a_list.append(orbit.a)
		e_list.append(orbit.e)
		inc_list.append(orbit.inc)
		Omega_list.append(orbit.Omega)
		omega_list.append(orbit.omega)
		total_integration_time += time.process_time() - start_t

	assert np.all(np.array(a_list) > 0), "some integrations failed (have hyperbolic orbits)"
	print(f"Integration Time: {total_integration_time:.2f} sec for {len(df_e)} asteroids. {total_integration_time/len(df_e):.4} sec / asteroid")

	# Extract only the orbital elments we need into a separate dataframe that is used with the ML model
	merged_df = pd.DataFrame({"Des'n": df_e["Des'n"],
							'a': np.abs(a_list), 
							'e': e_list, 
							'Incl.': inc_list, 
							'Node': Omega_list, 
							'Peri.': omega_list})
	return merged_df

def predict_linear_elements(merged_df):
	merged_df = merged_df.copy()
	# Linear proper element prediction
	# setup simulation that is used to rotate candidate asteroids into the invariable frame
	ref_sim = rb.Simulation()

	ref_sim.add("Sun", date="JD%f" % nesvorny_epoch)
	ref_sim.add("Jupiter", date="JD%f" % nesvorny_epoch)
	ref_sim.add("Saturn", date="JD%f" % nesvorny_epoch)
	ref_sim.add("Uranus", date="JD%f" % nesvorny_epoch)
	ref_sim.add("Neptune", date="JD%f" % nesvorny_epoch)
	ref_sim.move_to_com()

	L = ref_sim.angular_momentum()
	x_new = rb.Vec3d(L.y, -L.x, 0.0)

	# create a rotation we can apply later
	rot = rb.Rotation.to_new_axes(newz=L,newx=x_new)

	def rotate_to_invariable_frame(ast):
		# Get the orbital elements of the particle in the invariable frame
		sim = rb.Simulation()
		sun = ref_sim.particles[0]
		
		sim.add(
			m=sun.m,
			x=sun.x,
			y=sun.y,
			z=sun.z,
			vx=sun.vx,
			vy=sun.vy,
			vz=sun.vz
		)

		sim.add(m=0,
			a=ast["a"],
			e=ast["e"],
			inc=ast["Incl."],
			Omega=ast["Node"],
			omega=ast["Peri."],
			primary=sim.particles[0],
			date="JD%f" % nesvorny_epoch)
		
		sim.rotate(rot)

		p = sim.particles[-1]
		orb = p.orbit(primary=sim.particles[0])
		return orb

	# Load files for linear theory
	simpler_secular_theory = make_simpler_secular_theory()

	linear_invariable_elements = []

	# Calculate linear estimate for each candidate asteroid
	for i,ast in merged_df.iterrows():
		# get the asteroid's osculating elements in the invariable frame
		orb = rotate_to_invariable_frame(ast)
		# Calculate linear theory
		u0, v0, g0, s0 = linear_theory_prediction(orb.e, orb.inc, orb.pomega, orb.Omega, orb.a, simpler_secular_theory)

		linear_invariable_elements.append({
			'prope_linear':    abs(complex(u0)),
			'propsini_linear': np.sin(abs(complex(v0))),
			'g0':              g0,
			's0':              s0,
			'a':               orb.a,
			'e':               orb.e,
			'Incl.':           np.degrees(orb.inc),
			'Peri.':           np.degrees(orb.omega),
			'Node':            np.degrees(orb.Omega),
		})

	linear_invariable_df = pd.DataFrame(linear_invariable_elements)
	merged_df[linear_invariable_df.columns] = linear_invariable_df
	return merged_df

def predict_proper_elements(merged_df):
	# Predict the Proper Elements
	# Calculate feature vector for each asteroid
	node = np.deg2rad(merged_df["Node"])
	peri = np.deg2rad(merged_df["Peri."])
	inc = np.deg2rad(merged_df["Incl."])

	merged_df["ecospo"] = merged_df["e"] * np.cos(node + peri)
	merged_df["esinpo"] = merged_df["e"] * np.sin(node + peri)
	merged_df["sinicosO"] = np.sin(inc) * np.cos(node)
	merged_df["sinisinO"] = np.sin(inc) * np.sin(node)

	# Load trained models
	final_model_e = xgb.XGBRegressor()
	final_model_e.load_model("data/models/best_model_e_final.xgb")
	final_model_inc = xgb.XGBRegressor()
	final_model_inc.load_model("data/models/best_model_inc_final.xgb")

	# Use models to estimate proper elements, which will be stored in "pred_e" and "pred_sini"
	features_e = ['sinicosO', 'sinisinO', 'ecospo', 'esinpo', 'a', 'prope_linear']
	features_inc = ['sinicosO', 'sinisinO', 'ecospo', 'esinpo', 'a', 'propsini_linear']

	dele = final_model_e.predict(merged_df[features_e])
	delsini = final_model_inc.predict(merged_df[features_inc])

	merged_df["pred_e"] = merged_df["e"] + dele
	merged_df["pred_sini"] = np.sin(np.deg2rad(merged_df["Incl."])) + delsini

	return merged_df

# Family Classification
def calculate_d(a_p, delta_a_p, delta_e_p, delta_sin_i_p):
	"""
	Arguments:
		a_p: average semi-major axis for the two asteroids
		delta_a_p: difference in semi-major axis between the two asteroids
		delta_e_p: difference in eccentricity axis between the two asteroids
		delta_sin_i_p: difference in sin(inclination) axis between the two asteroids
	"""
	numerator = 3e4  # 3 × 10^4 m/s
	denominator = np.sqrt(a_p)
	term1 = (delta_a_p / a_p) ** 2
	term2 = 2 * (delta_e_p ** 2)
	term3 = 2 * (delta_sin_i_p ** 2)
	inside_sqrt = (5 / 4) * term1 + term2 + term3
	d = (numerator / denominator) * np.sqrt(inside_sqrt)
	return d

def prep_family_data(df_d, df_merged_elements, desired_d = "d(80% Percent)"):
	filenames = list(Path('data/family_tables').glob('*.csv'))

	family_file_map = { f.stem: f for f in filenames }

	family_name_map = (
		df_d.assign(Number=df_d["File Name"].astype(str))
			.set_index("Number")["Family Name"]
			.to_dict()
	)

	# turn df_d into a dictionary so we can more easily lookup thresholds
	d_cutoff_map = (
		df_d.assign(Number=df_d["File Name"].astype(str))
			.set_index("Number")[desired_d] # use the desired d value selected in the cell above
			.to_dict()
	)

	df_lookup = df_merged_elements[["Des'n", "a", "prope", "propsini", "test_set"]].copy()

	# gather all data for each family
	family_data = {}
	fam_main_asteroids = []
	for family_id, file_path in tqdm(family_file_map.items()):
		if family_id not in d_cutoff_map:
			print(f"{family_id} not in d_cutoff_map")
			continue

		df_family = read_family_file(file_path)
		df_family = df_family[["PackedName"]]
		
		main_desn = df_family.iloc[0, 0]
		ast_f = df_merged_elements[df_merged_elements["Des'n"] == str(main_desn)]
		fam_main_asteroids.append([family_id, ast_f['a'].values[0], ast_f['prope'].values[0], ast_f['propsini'].values[0]])

		fam = df_family.merge(
			df_lookup,
			left_on="PackedName",
			right_on="Des'n",
			how="inner"
		)

		if fam.empty:
			print(f"family {family_id} is empty")
			continue

		family_data[family_id] = {
			"Des'n": fam["Des'n"],
			"test_set": fam["test_set"].to_numpy(int),
			"a": fam["a"].to_numpy(float),
			"e": fam["prope"].to_numpy(float),
			"sini": fam["propsini"].to_numpy(float),
			"d_cutoff": d_cutoff_map[family_id],
		}
	
	# Setup a KNN to find the distance between each candidate asteroid and every family
	main_family_data_df = pd.DataFrame(fam_main_asteroids, columns=["family_id", "a", "prope", "propsini"])
	family_data_knn=NearestNeighbors(n_neighbors=5,
						algorithm='auto',
						metric=lambda a,b: calculate_d((a[0]+b[0])/2, a[0]-b[0], a[1]-b[1], a[2]-b[2]) # 0: a, 1: prope, 2: propsini
	)
	family_data_knn.fit(main_family_data_df[["a", "prope", "propsini"]], main_family_data_df["family_id"])

	return family_name_map, family_data, family_data_knn, main_family_data_df
# %%
df_merged_elements = pd.read_csv("data/merged_elements.csv", dtype={"Des'n": 'str'})
df_d = pd.read_csv("data/d_cutoff_80_95_percent.csv", index_col=0)
family_name_map, family_data, family_data_knn, main_family_data_df = prep_family_data(df_d, df_merged_elements, desired_d = "d(95% Percent)")
# %%
true_families = []
des = []

all_family_des = []

# pick one random asteroid from the test set in each family
for family_id, dat in family_data.items():
	desns = dat["Des'n"]
	all_family_des.extend(desns)

	# exclude the first memeber of each family, since we use those to pick the top 5
	desns = desns[1:]

	# ensure there are enough members in the family
	no_in_test_set = df_d[df_d['File Name'] == family_id]["Test family number"].to_list()[0]
	if no_in_test_set < 5:
		print(f"skipped {family_id}. insufficient members in the test set ({no_in_test_set})")
		continue
	
	# make sure we pick one which starts with a "K" and have length >= 7 so it can be looked up in the horizons database
	desns = desns[desns.str.startswith('K') & (desns.str.len() == 7)]
	if len(desns) == 0:
			print(f"skipped {family_id}. no asteroids left in family can be queried from the horizons database")
			continue

	true_families.append(family_id)
	des.append(desns.sample(1, random_state=0, ignore_index=True).to_list()[0])

# get all the asterods in the test set, and not assigned to any family according to the prevous cell
test_asteroid_no_family = df_merged_elements[~df_merged_elements["Des'n"].isin(all_family_des) & df_merged_elements['test_set']==1]["Des'n"]
# make sure we pick one which starts with a "K" and have length >= 7 so it can be looked up in the horizons database
test_asteroid_no_family = test_asteroid_no_family[
	test_asteroid_no_family.str.startswith('K') & (test_asteroid_no_family.str.len() == 7)
]
samples = test_asteroid_no_family.sample(len(des), random_state=1, ignore_index=True).to_list()

true_families.extend([""] * len(des))
des.extend(samples)
# %%
epoch = 2460400.5
df_e = query_asteroids_at_epoch(des, epoch)

merged_df = integrate_asterods_to_nesvorny_epoch(df_e, epoch)

merged_df = predict_linear_elements(merged_df)

merged_df = predict_proper_elements(merged_df)
# %%
# Now compare each candidate asteroid against all the family members in the top 5 families it is closest to
# if it is closer than the d threshold of any family, we assume it is in that family

top5_families_all = []
matched_families_all = []

for i,ast in merged_df.iterrows():
	# get the row in merged_df which corresponds to this candidate (assume there is only 1)
	ast_desn = ast["Des'n"]
	ast_a = ast["a"]
	ast_prope = ast["pred_e"]
	ast_propsini = ast["pred_sini"]

	# get the 5 closest families from the KNN
	top5_families_dists, top5_families_idxs = family_data_knn.kneighbors(
		[ast[["a", "pred_e", "pred_sini"]].to_list()],
		5,
		return_distance=True
	)
	top5_families = main_family_data_df["family_id"][top5_families_idxs[0]]
	top5_families_all.append(top5_families.to_list())


	matched_families = []
	for family_id in top5_families:
		if family_id not in family_data:
			print(f"{family_id} is missing from family_data")
			continue

		fam = family_data[family_id]

		da = fam["a"] - ast_a
		de = fam["e"] - ast_prope
		dsini = fam["sini"] - ast_propsini

		d = calculate_d((ast_a+fam["a"])/2, da, de, dsini)
		# remove the asteroid currently being evaluated if it exists in the family
		d = d[~(fam["Des'n"] == ast_desn)]

		if np.min(d) <= fam["d_cutoff"]:
			matched_families.append(family_id)

	matched_families_all.append(matched_families)

results_df = pd.DataFrame({"Des'n": merged_df["Des'n"].tolist(), "matched_families":matched_families_all, "top5_families": top5_families_all})
results_df["true_family"] = true_families
results_df
# %%

n_correct = 0
n_correct_in_family = 0
n_correct_not_in_family = 0
for r, ast in results_df.iterrows():
	# if the family was matched to multiple, count it as correct
	if len(ast['matched_families']) > 1:
		print(f"\nmultiple families matched to asteroids {ast["Des'n"]} ({ast['true_family']})")
		print([family_name_map[f] for f in ast['matched_families']], ast['matched_families'])
		# # if any of the families it was matched to was the right one
		# if ast['true_family'] in ast['matched_families']:
		# 	n_correct += 1
		# 	n_correct_in_family += 1
		# if the closest (first since they are sorted) was the right one
		if ast['true_family'] == ast['matched_families'][0]:
			n_correct += 1
			n_correct_in_family += 1
	# if the family was matched to the correct one count it as correct
	if len(ast['matched_families']) == 1 and ast['matched_families'][0] == ast['true_family']:
		n_correct += 1
		n_correct_in_family += 1
	# if it should't have been matched to any, and it wasnt, count it as correct
	if len(ast['matched_families']) == 0 and ast['true_family'] == '':
		n_correct += 1
		n_correct_not_in_family += 1

print()
print(f"Accuracy (overall): {n_correct/len(results_df):.3f}")
print(f"Accuracy (in family): {n_correct_in_family/(len(results_df)/2):.3f}")
print(f"Accuracy (not in family): {n_correct_not_in_family/(len(results_df)/2):.3f}")
# %%
# check the asteroids that were assigned to multiple families
# for i,f in enumerate(['highi_63530_2001pg20_fam3', 'pristine_37981_1998hd130_fam3']): # same family
for i,f in enumerate(['outer_29880_andytran_fam3', 'outer_991_mcdonalda_fam3']): # different families
    fam_prope = family_data[f]["e"]
    fam_propsini = family_data[f]["sini"]
    plt.scatter(fam_prope, fam_propsini, s = 50-25*i, label = family_name_map[f])
plt.legend()
# %%
# visualize first 5 asteroids for debugging

# Plot the detected asteroids with their family in the proper elements phase space
n = 5
fig, axes = plt.subplots(n, 1, figsize=(10, int(n*5)))

for i in range(n):
	family_ids = results_df.iloc[i]["matched_families"]
	### RIGHT PLOT
	# plot the family we identified the asteroid with
	axins = axes[i].inset_axes([1.2, 0, 0.7, 0.7])
	if len(family_ids) != 0:
		fam_prope = family_data[family_ids[0]]["e"]
		fam_propsini = family_data[family_ids[0]]["sini"]
		axins.scatter(fam_prope, fam_propsini, c = "grey", s = 10, alpha = 0.5, label = "Family members")
	# plot the candidate asteroid
	axins.scatter(merged_df.iloc[i]["pred_e"], merged_df.iloc[i]["pred_sini"], c = "black", marker='*', s = 100)
	axins.scatter(merged_df.iloc[i]["pred_e"], merged_df.iloc[i]["pred_sini"], c = "red", marker='*', s = 35, label = merged_df.iloc[i]["Des'n"])
	axins.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
	axins.set_aspect(1)

	# connect the inset and large plots
	axes[i].indicate_inset_zoom(axins, edgecolor="black")

	### LEFT PLOT
	# plot all potential families
	top5_families = results_df.iloc[i]["top5_families"]
	for f in top5_families:
		fam_prope = family_data[f]["e"]
		fam_propsini = family_data[f]["sini"]
		axes[i].scatter(fam_prope, fam_propsini, s = 10, alpha = 0.3, label = family_name_map[f])

	# plot the asteroid
	axes[i].scatter(merged_df.iloc[i]["pred_e"], merged_df.iloc[i]["pred_sini"], c = "black", marker='*', s = 200)
	axes[i].scatter(merged_df.iloc[i]["pred_e"], merged_df.iloc[i]["pred_sini"], c = "red", marker='*', s = 100, label = merged_df.iloc[i]["Des'n"])

	leg = axes[i].legend(loc="best")
	for lh in leg.legend_handles: 
		lh.set_alpha(1)

	axes[i].set_aspect(1)

plt.tight_layout(pad=2)
# %%
### Visualize the asteroid phase space
# to see where the asteroids we're testing are relative to families and the background distribution
fig, axs = plt.subplots(2, 1, figsize=(8,8))

axs[0].scatter(
    df_merged_elements['a'][df_merged_elements['test_set'] == 1][::10],
    df_merged_elements['prope'][df_merged_elements['test_set'] == 1][::10],
    s=8,
    alpha=0.02,
)

# axs[0].set_xlabel("Proper Semi-major axis (AU)")
axs[0].set_ylabel("Proper Eccentricity")

axs[1].scatter(
    df_merged_elements['a'][df_merged_elements['test_set'] == 1][::10],
    df_merged_elements['propsini'][df_merged_elements['test_set'] == 1][::10],
    s=8,
    alpha=0.02,
)

axs[1].set_xlabel("Proper Semi-major axis (AU)")
axs[1].set_ylabel("Proper Inclination")

for i, (family_id, dat) in enumerate(family_data.items()):
	axs[0].scatter(dat["a"], dat["e"], s=0.1, color='black', label="family" if i == 0 else None)
	axs[1].scatter(dat["a"], dat["sini"], s=0.1, color='black')

axs[0].scatter(
	merged_df[results_df['true_family'] != '']['a'],
	merged_df[results_df['true_family'] != '']['pred_e'],
	color='green',
	s=2,
	label='test in family'
)

axs[0].scatter(
	merged_df[results_df['true_family'] == '']['a'],
	merged_df[results_df['true_family'] == '']['pred_e'],
	color='red',
	s=2,
	label='test not in family'
)

axs[1].scatter(
	merged_df[results_df['true_family'] != '']['a'],
	merged_df[results_df['true_family'] != '']['pred_sini'],
	color='green',
	s=2,
)

axs[1].scatter(
	merged_df[results_df['true_family'] == '']['a'],
	merged_df[results_df['true_family'] == '']['pred_sini'],
	color='red',
	s=2,
)

lgnd = axs[0].legend()
for handle in lgnd.legend_handles:
    handle.set_sizes([20])

plt.tight_layout()
plt.show()
# %%
