import ...
#TODO: add back the libraries

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using {device}")

train_VAE: bool = True

if train_VAE:

    X_train, X_val, X_test, Y_train, Y_val, Y_test = import_data_labels(mask="all")
    
    num_features = X_train.shape[-1]
    input_dim = 64   # Global latent dimension
    latent_dim = 16  # Local latent dimension

    model = Autoencoder(
        num_features=num_features,
        input_dim=input_dim,
        latent_dim=latent_dim,
    )
    
    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4
    )
    model = train_autoencoder(
                model, 
                X_train, 
                X_val, 
                criterion, 
                optimizer, 
                1000, 
                "./CNN_prediction/",
                patience = 100,
                delta=1e-5,
                batch_size=128,
                beta_local=0.01,
                beta_global=0.01,
                device=device
            )

    reconstruction, feature_mse, feature_mae = test_autoencoder(
        model,
        X_test,
        device=device
    )

else:
    test_autoencoder(...)
