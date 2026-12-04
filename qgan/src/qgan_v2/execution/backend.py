import numpy as np
import os
import pickle
import datetime as dt
from pathlib import Path

from qiskit_ibm_runtime import EstimatorV2 as EstimatorV2_rh, QiskitRuntimeService, Session
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from qiskit_aer import AerSimulator
from qiskit_aer.primitives import EstimatorV2 as EstimatorV2_sim
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.fake_provider import FakeSherbrooke

from qgan_v2.storage.paths import (
    get_real_backend_filename,
    get_run_backend_filename,
    get_shared_real_backend_filename,
)
from qgan_v2.config.validation import validate_backend_capacity, warn_simulation_memory

#- Create backend -#

# Get shots from precision
def get_shots(precision):
    if np.isclose(precision, 0, atol=1e-8):
        return None
    else:
        return int(1/(precision**2))
    

# Get precision from shots
def get_precision(shots):
    if shots is None or shots <= 0:
        return 0.0
    return 1 / np.sqrt(shots)


# Get train backend options dict
def get_train_sim_options(config):
    sim_backend_options = config['backend']['simulator']
    execution_type = config['experiment']['execution_type']
    precision = 0 if execution_type == 'noiseless' else config['backend']['precision']
    
    sim_options = {
        'method': sim_backend_options['noisy_method'] if execution_type in ['noisy', 'fake_real', 'real'] else sim_backend_options['noiseless_method'],
        'precision': sim_backend_options['data_type'],
        'shots': get_shots(precision),
        'seed_simulator': config['run']['seed'],
        'max_parallel_threads': sim_backend_options['max_parallel_threads'],
        'max_parallel_experiments': sim_backend_options['max_parallel_experiments'],
        'max_parallel_shots': sim_backend_options['max_parallel_shots'],
    }

    if sim_backend_options['device'] == "GPU":
        sim_options['device'] = "GPU"
        sim_options.update(sim_backend_options['gpu'])

    return sim_options


# Get evaluation backend options dict
def get_eval_sim_options(config):
    sim_backend_options = config['backend']['simulator']

    sim_options = {
        'method': sim_backend_options['noiseless_method'],
        'precision': sim_backend_options['data_type'],
        'shots': None,
        'seed_simulator': config['run']['seed'],
        'max_parallel_threads': sim_backend_options['max_parallel_threads'],
        'max_parallel_experiments': sim_backend_options['max_parallel_experiments'],
        'max_parallel_shots': sim_backend_options['max_parallel_shots'],
    }

    if sim_backend_options['device'] == "GPU":
        sim_options['device'] = "GPU"
        sim_options.update(sim_backend_options['gpu'])

    return sim_options


# Create real backend
def create_real_backend(real_backend_options):
    service = QiskitRuntimeService()
    backend = service.backend(real_backend_options['name']) #backend = service.least_busy(min_num_qubits=30)

    return service, backend


# User confirmation before Runtime execution
def confirm_runtime_execution(backend):
    answer = input(f"You are about to execute on: {backend.name}. Type 'yes' to continue: ")

    if answer.strip().lower() != "yes":
        raise RuntimeError("Runtime execution cancelled by user.")


# Create fake real backend
def create_fake_real_backend():
    return FakeSherbrooke()


# Create noiseless backend
def create_noiseless_backend(sim_options):
    backend = AerSimulator(**sim_options)
    backend.options.shots = sim_options['shots']
    return backend


# Create noisy backend
def create_noisy_backend(sim_options, real_backend_info, noisy_backend_mapping):
    noise_model = real_backend_info["noise_model"]

    if noisy_backend_mapping == "hardware":
        backend = AerSimulator(
            noise_model=noise_model,
            coupling_map=real_backend_info["coupling_map"],
            basis_gates=real_backend_info["basis_gates"],
            **sim_options
        )
        backend._target = real_backend_info["target"]

    elif noisy_backend_mapping == "noise_model":
        backend = AerSimulator(
            noise_model=noise_model,
            basis_gates=noise_model.basis_gates,
            **sim_options
        )

    else:
        raise ValueError(f"Unsupported noisy backend mapping: {noisy_backend_mapping}")

    backend.options.shots = sim_options['shots']
    return backend


# Get real backend info dict
def get_real_backend_info(real_backend):
    return {
        "name": real_backend.name,
        "target": real_backend.target,
        "configuration": real_backend.configuration(),
        "properties": real_backend.properties(),
        "basis_gates": real_backend.operation_names,
        "coupling_map": real_backend.coupling_map,
        "noise_model": NoiseModel.from_backend(real_backend)
    }


# Create real backend session and estimator
def create_real_estimator(backend, real_estimator_options):
    # Create session
    session = Session(backend=backend, max_time="8h")

    # Create estimator for real hardware
    estimator = EstimatorV2_rh(mode=session, options=real_estimator_options)

    return session, estimator


# Create estimator for simulation
def create_sim_estimator(backend):
    estimator = EstimatorV2_sim(
        options = {
            "default_precision": get_precision(backend.options['shots']),
            "backend_options": backend.options,
        })
    
    return estimator


# Create preset pass manager
def create_pm(backend, config):
    # Use the same configured transpilation options for every backend
    transpilation = config['backend']['transpilation']
    pm = generate_preset_pass_manager(
        optimization_level=transpilation['optimization_level'],
        backend=backend,
        layout_method=transpilation['layout_method'],
        routing_method=transpilation['routing_method'],
        seed_transpiler=config['run']['seed'],
    )

    return pm


# Save backend file
def create_backend_file(backend_dict, filename):
    Path(filename).parent.mkdir(parents=True, exist_ok=True)

    with open(filename, "wb") as f:
        pickle.dump(backend_dict, f)

    print("Backend file created.")


# Load backend file (just for simulation)
def load_backend_file(filename):
    with open(filename, "rb") as f:
        backend_dict = pickle.load(f)

    return backend_dict


# Load or create real backend info
def load_or_create_real_backend_info(config, real_backend=None):
    real_backend_options = config['backend']['real']
    filename = get_real_backend_filename(config)

    if real_backend_options['reset_info'] or not os.path.exists(filename):
        if real_backend is None:
            _, real_backend = create_real_backend(real_backend_options)
        
        real_backend_info = get_real_backend_info(real_backend)
        create_backend_file(real_backend_info, filename)

    try:
        return load_backend_file(filename)
    except Exception as exc:
        print(f"Could not load cached backend info: {type(exc).__name__}: {exc}")
        print("Recreating backend info.")

        if real_backend is None:
            _, real_backend = create_real_backend(real_backend_options)

        real_backend_info = get_real_backend_info(real_backend)
        create_backend_file(real_backend_info, filename)
        return load_backend_file(filename)


# Load or create fake real backend info
def load_or_create_fake_real_backend_info(config, sherbrooke_backend=None):
    real_backend_options = config['backend']['real']
    filename = get_real_backend_filename(config)

    if real_backend_options['reset_info'] or not os.path.exists(filename):
        if sherbrooke_backend is None:
            sherbrooke_backend = create_fake_real_backend()

        real_backend_info = get_real_backend_info(sherbrooke_backend)
        create_backend_file(real_backend_info, filename)

    try:
        return load_backend_file(filename)
    except Exception as exc:
        print(f"Could not load cached fake backend info: {type(exc).__name__}: {exc}")
        print("Recreating fake backend info.")

        if sherbrooke_backend is None:
            sherbrooke_backend = create_fake_real_backend()

        real_backend_info = get_real_backend_info(sherbrooke_backend)
        create_backend_file(real_backend_info, filename)
        return load_backend_file(filename)



#- Backend management -#

# Load backend options and create backends
def create_backends(config, save_real_backend_info=True, save_backend_file=None):
    # Give resource guidance without guessing the job's usable memory limit.
    warn_simulation_memory(config)

    if save_backend_file is None:
        save_backend_file = config['backend']['save_backend_file']

    # Save backend options file
    if save_backend_file:
        filename = get_run_backend_filename(config)
        
        # Reset backend file
        if config['backend']['reset'] or not os.path.exists(filename):
            backend_dict = {
                'timestamp': dt.datetime.now(dt.timezone.utc),
                'train_backend_dict': get_train_sim_options(config),
                'eval_backend_dict': get_eval_sim_options(config),
            }
            
            create_backend_file(backend_dict, filename)

        # Load backend file
        backend_dict = load_backend_file(filename)
    
    else:
        backend_dict = {
            'timestamp': dt.datetime.now(dt.timezone.utc),
            'train_backend_dict': get_train_sim_options(config),
            'eval_backend_dict': get_eval_sim_options(config),
        }

    # Evaluation is always ideal noiseless simulation
    backend_dict['eval_backend_dict'] = get_eval_sim_options(config)


    # Create train backend
    execution_type = config['experiment']['execution_type']
    noisy_backend_mapping = config['backend']['simulator']['noisy_backend_mapping']
    real_backend_options = config['backend']['real']
    real_estimator_options = dict(real_backend_options['estimator'])

    # Runtime estimators own their default precision
    if config['backend']['precision'] > 0:
        real_estimator_options['default_precision'] = config['backend']['precision']

    # Create backend
    if execution_type == "real":
        _, train_backend = create_real_backend(real_backend_options)

        if real_backend_options['confirm_runtime_execution']:
            confirm_runtime_execution(train_backend)

        session, train_estimator = create_real_estimator(train_backend, real_estimator_options)

        if save_real_backend_info:
            real_backend_info = load_or_create_real_backend_info(config, train_backend)

    elif execution_type == "fake_real":
        train_backend = create_fake_real_backend()

        if real_backend_options['confirm_runtime_execution']:
            confirm_runtime_execution(train_backend)

        # Use the Runtime estimator against the local fake backend
        session, train_estimator = create_real_estimator(train_backend, real_estimator_options)

        if save_real_backend_info and real_backend_options["info_storage"] == "run":
            real_backend_info = load_or_create_fake_real_backend_info(config, train_backend)

    elif execution_type == "noisy":
        # Save real backend info
        if save_real_backend_info:
            real_backend_info = load_or_create_real_backend_info(config)
        else:
            _, real_backend = create_real_backend(real_backend_options)
            real_backend_info = get_real_backend_info(real_backend)

        sim_options = backend_dict['train_backend_dict']

        train_backend = create_noisy_backend(sim_options, real_backend_info, noisy_backend_mapping)
        session = None
        train_estimator = create_sim_estimator(train_backend)

    elif execution_type == "noiseless":
        sim_options = backend_dict['train_backend_dict']

        train_backend = create_noiseless_backend(sim_options)
        session = None
        train_estimator = create_sim_estimator(train_backend)
    else:
        raise ValueError(f"Unsupported execution_type: {execution_type}")

    validate_backend_capacity(config, train_backend)

    # Transpilation method
    train_pm = create_pm(train_backend, config)


    # Create eval backend
    sim_options = backend_dict['eval_backend_dict']
    eval_backend = create_noiseless_backend(sim_options)
    eval_estimator = create_sim_estimator(eval_backend)
    eval_pm = create_pm(eval_backend, config)


    return session, train_backend, train_estimator, train_pm, eval_backend, eval_estimator, eval_pm


#- Real backend info reset -#

# Reset real backend info
def reset_real_backend_info(real_backend_options):
    if real_backend_options["id"] is None:
        real_backend_options["id"] = real_backend_options["name"]

    # Get real backend info
    _, train_backend = create_real_backend(real_backend_options)
    real_backend_info = get_real_backend_info(train_backend)

    # Create real backend info file
    config = {'backend': {'real': real_backend_options}}
    real_backend_filename = get_shared_real_backend_filename(config)
    create_backend_file(real_backend_info, real_backend_filename)

    print(real_backend_info)
    return real_backend_info


#- Main -#

if __name__ == "__main__":
    # Real backend options example
    real_backend_options = {
        'id': "ibm_basquecountry",
        'name': "ibm_basquecountry",
        'reset_info': False,
        'confirm_runtime_execution': True,
        'estimator': {
            'resilience_level': 1,
            'dynamical_decoupling': {
                'enable': True
            }
        }
    }

    reset_real_backend_info(real_backend_options)
