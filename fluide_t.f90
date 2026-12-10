Program FluidSolver

   implicit none


   integer, parameter :: nfy=10, nfz=10
   integer, parameter :: nny=9, nnz=9
   integer, parameter :: nfpar_ifs_global=nfy*nfz
   integer, parameter :: nnpar_ifs_global=nny*nnz

   double precision, parameter :: Lx=0.1d0, Ly=0.1d0, H=1.0d0
! ---------------------------------------------------------------------------  
   integer :: imesg
   integer :: i_restart


   
   
   integer :: itt,itte,itnl,itnlmax


   
   double precision :: tc ! current time
   double precision :: dt ! time step


   double precision, dimension(nfpar_ifs_global) :: Xf_ifs,Yf_ifs,Zf_ifs
   double precision, dimension(nfpar_ifs_global) :: dfx_ifs,dfy_ifs,dfz_ifs

   double precision, dimension(nnpar_ifs_global) :: X_ifs,Y_ifs,Z_ifs
   double precision, dimension(nnpar_ifs_global) :: X0_ifs,Y0_ifs,Z0_ifs
   double precision :: save_etat   ! etat du fluide pour le checkpoint : vide, le fluide test ne calcule rien
   double precision, dimension(nnpar_ifs_global) :: Ux_ifs,Uy_ifs,Uz_ifs

   integer :: i,j,k

   integer :: l

    integer :: ecrireCheckpoint, lireCheckpoint
   integer :: onGoing
   integer, dimension(nfpar_ifs_global) :: idsFaces
   integer, dimension(nnpar_ifs_global) :: idsNoeuds
   double precision, dimension(3, nfpar_ifs_global) :: coordsFaces, forceFaces
   double precision, dimension(3, nnpar_ifs_global) :: coordsNoeuds, deplNoeuds
 



   ! Face samples on the interface x=-Lx/2.
   Do j=1,nfz
      Do i=1,nfy
         k=i + nfy*(j-1)
         Xf_ifs(k)=-0.5d0*Lx
         Yf_ifs(k)=-0.5d0*Ly + Ly*real(i-1,kind=8)/real(nfy-1,kind=8)
         Zf_ifs(k)=H*real(j-1,kind=8)/real(nfz-1,kind=8)
      enddo
   enddo

   Do k=1,nfpar_ifs_global
      dfx_ifs(k)=0.1d0
      dfy_ifs(k)=-0.1d0
      dfz_ifs(k)=0.05d0
   enddo

   ! Node samples cover the same interface with a different resolution.
   Do j=1,nnz
      Do i=1,nny
         k=i + nny*(j-1)
         X_ifs(k)=-0.5d0*Lx
         Y_ifs(k)=-0.5d0*Ly + Ly*real(i-1,kind=8)/real(nny-1,kind=8)
         Z_ifs(k)=H*real(j-1,kind=8)/real(nnz-1,kind=8)
      enddo
   enddo

   ! positions initiales des noeuds : le solide envoie un deplacement total depuis cet etat
   X0_ifs=X_ifs
   Y0_ifs=Y_ifs
   Z0_ifs=Z_ifs


  
! --------------------------------------------------------------------------- 
   imesg=6

   i_restart=0

   itte=1000
!   itte=1
   itnlmax=3

   ! dt est donne par preCICE a chaque pas (time-window-size de precice-config.xml)
   tc=0.0d0
   Ux_ifs=0.0d0
   Uy_ifs=0.0d0
   Uz_ifs=0.0d0

   call precicef_create("Fluid", "precice-config.xml", 0, 1)

   do l=1,nfpar_ifs_global
      coordsFaces(1,l)=Xf_ifs(l)
      coordsFaces(2,l)=Yf_ifs(l)
      coordsFaces(3,l)=Zf_ifs(l)
   
   enddo
   call precicef_set_mesh_vertices("Fluid-Mesh-Faces", nfpar_ifs_global, coordsFaces, idsFaces)

   do l=1,nnpar_ifs_global
      coordsNoeuds(1,l)=X_ifs(l)
      coordsNoeuds(2,l)=Y_ifs(l)
      coordsNoeuds(3,l)=Z_ifs(l)
   enddo


   call precicef_set_mesh_vertices("Fluid-Mesh-Nodes", nnpar_ifs_global, coordsNoeuds, idsNoeuds)

   call precicef_initialize()

   
   
   ! --------------------------------------------------------------------------- 
   ! Temporal loop
   ! ---------------------------------------------------------------------------     
   Do itt=1,itte
   
      ! pas de temps impose par preCICE : jusqu'a la fin de la fenetre de couplage
      call precicef_get_max_time_step_size(dt)

      ! time definition (tc : temps au debut du pas)
      write(imesg,*) 'Time:', tc  

      ! iterations de couplage : le pas est refait tant que preCICE demande de relire le checkpoint
      lireCheckpoint=1
      do while (lireCheckpoint == 1)

         call precicef_requires_writing_checkpoint(ecrireCheckpoint)

         ! checkpoint : on sauvegarde l'etat du fluide au debut de la fenetre (vitesse, pression...)
         ! les X n'en font pas partie : ils sont recalcules a chaque iteration par X = X0 + U
         if (ecrireCheckpoint == 1) then
            ! save_etat = etat
         end if

         call precicef_read_data("Fluid-Mesh-Nodes", "Displacement",  nnpar_ifs_global,idsNoeuds , dt ,deplNoeuds)


         do l=1,nnpar_ifs_global
            Ux_ifs(l)=deplNoeuds(1,l)
            Uy_ifs(l)=deplNoeuds(2,l)
            Uz_ifs(l)=deplNoeuds(3,l)
         enddo

         ! mise a jour de la position des noeuds de l'interface : X = X0 + U
         X_ifs=X0_ifs+Ux_ifs
         Y_ifs=Y0_ifs+Uy_ifs
         Z_ifs=Z0_ifs+Uz_ifs



         ! --------------------------------------------------------------------------- 
         ! Non-linear loop
         ! ---------------------------------------------------------------------------        
         do itnl=1,itnlmax
      
            ! first non-linear iteration
            if (itnl.eq.1) then

            endif


            ! xxxxxxxxxxxxxxxxxxx
            ! Fluid resolution
            ! (non-linear loop)
            ! xxxxxxxxxxxxxxxxxxx
            ! Update of the output values of the fluid solver
         
            ! TO BE UPDATED TO TEST THE CO-SIMULATION
         

     
         enddo ! itnl

         do l=1,nfpar_ifs_global
            forceFaces(1,l)=dfx_ifs(l)
            forceFaces(2,l)=dfy_ifs(l)
            forceFaces(3,l)=dfz_ifs(l)
         enddo

         call precicef_write_data("Fluid-Mesh-Faces", "Force", nfpar_ifs_global, idsFaces, forceFaces)


         call precicef_advance(dt)

         call precicef_requires_reading_checkpoint(lireCheckpoint)
         if (lireCheckpoint == 1) then
            ! fenetre refaite : on repart de l'etat sauvegarde
            ! etat = save_etat
         end if

      enddo ! iterations de couplage

      ! pas accepte par preCICE : le temps avance
      tc=tc+dt

      ! fin du couplage (max-time atteint) : on sort avant itte
      call precicef_is_coupling_ongoing(onGoing)
      if (onGoing == 0) exit

      ! --------------------------------------------------------------------------- 
      ! End Non-linear loop
      ! ---------------------------------------------------------------------------
      
   Enddo ! itt
   ! --------------------------------------------------------------------------- 
   ! End temporal loop
   ! ---------------------------------------------------------------------------    

   call precicef_finalize()

   CALL SLEEP(3)

      

   write(imesg,*) 'END Dummy fluid solver'



Endprogram FluidSolver