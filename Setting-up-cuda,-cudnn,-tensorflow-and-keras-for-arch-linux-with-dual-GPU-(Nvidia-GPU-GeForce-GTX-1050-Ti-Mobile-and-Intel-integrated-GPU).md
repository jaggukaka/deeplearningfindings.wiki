1. Setting up cuda, cudnn, tensorflow and keras on arch linux is pretty straight forward, but there's lack of decent documentation. This gist will help you setup the above with few simple steps and gives some trouble shooting tips as well.

2. Firstly, DONOT enable GPU using either bumblebee or optimus-manager on the machine, these are not required. If required you can later install optimus-manager, but the keras programs can be run just by having optimus-manager mode in intel.

3. Install cuda/cudnn using following command
   
   `$ sudo pacman -S cuda cudnn`
4. Install nvidia-dkms and nvidia-utils using following command
   
   `$ sudo pacman -S nvidia-dkms nvidia-utils`

5. These many take quite a bit of time based on your network speed, also make sure there is ample space in your root directory as these packages comsume upto 5-10GB disk space.

6. Please DONOT change any grub configurations as mentioned in some of the blogs, specifiall DONOT set `nvidia-drm.modeset=1` in the `/etc/default/grub` and DONOT add modules `nvidia, nvidia_modeset, nvidia_uvm and nvidia_drm` to your initramfs in `/etc/mkinicpio.conf`, these are not required to run keras models.

7. Also please DONOT run `$ nvidia-xconfig`, if at all you run it, you may run into blank blinking screen problem which is most probably due to the bad xconf file created. You can delete this file by logging into cmd mode (tty mode) on startup, this you can do by pressing `ctrl + alt + f2` on arch linux. If f2 does not take you there, try other function keys with ctrl + atl. Once you are in the tty mode, login with your creds and delete the file `/etc/X11/xorg.conf`, please delete this only if you have never edited or created this file by yourself and if you are sure it is created by nvidia-xconfig command.
8. General linux Tip : After the above step, you should possibly get rid of the blank blinking cursor screen. Generally if you see any that on startup display/graphics are not starting and you are stuck at blank screen, you can always restart and on restart edit the grub params for the OS and remove the the entries `"quiet"` for the param `GRUB_CMDLINE_LINUX_DEFAULT` and `GRUB_CMDLINE_LINUX`. This makes sure you can see the starup logs on start up and from there you can debug your problem.
9.  Install linux-headers packages from arch repo for the right kernel version. (Present under `/usr/lib/modules/<version>-arch1-1`), You can verify this by running, this will load nvidia modules, if this fails mostly the relevent linux-headers packages are missing, please install those.
```Shell
$ sudo modprobe nvidia
```
The latest linux-headers modules can be found at https://www.archlinux.org/packages/core/x86_64/linux-headers/, you can install it by running the following command
```Shell
$ sudo pacman -S linux-headers
```
10. If everything so far is good, you can go to `/opt/cuda` and copy the samples folder to your home directory, then run the following commands
    
```Shell
$ cd ~/samples/1_Utilities/deviceQuery
$ ./deviceQuery
```

The above should give an output similar to following
```Shell
./deviceQuery Starting...

 CUDA Device Query (Runtime API) version (CUDART static linking)

Detected 1 CUDA Capable device(s)

Device 0: "GeForce GTX 1050 Ti"
  CUDA Driver Version / Runtime Version          10.2 / 10.1
  CUDA Capability Major/Minor version number:    6.1
  Total amount of global memory:                 4040 MBytes (4236312576 bytes)
  ( 6) Multiprocessors, (128) CUDA Cores/MP:     768 CUDA Cores
  GPU Max Clock rate:                            1620 MHz (1.62 GHz)
  Memory Clock rate:                             3504 Mhz
  Memory Bus Width:                              128-bit
  L2 Cache Size:                                 1048576 bytes
  Maximum Texture Dimension Size (x,y,z)         1D=(131072), 2D=(131072, 65536), 3D=(16384, 16384, 16384)
  Maximum Layered 1D Texture Size, (num) layers  1D=(32768), 2048 layers
  Maximum Layered 2D Texture Size, (num) layers  2D=(32768, 32768), 2048 layers
  Total amount of constant memory:               65536 bytes
  Total amount of shared memory per block:       49152 bytes
  Total number of registers available per block: 65536
  Warp size:                                     32
  Maximum number of threads per multiprocessor:  2048
  Maximum number of threads per block:           1024
  Max dimension size of a thread block (x,y,z): (1024, 1024, 64)
  Max dimension size of a grid size    (x,y,z): (2147483647, 65535, 65535)
  Maximum memory pitch:                          2147483647 bytes
  Texture alignment:                             512 bytes
  Concurrent copy and kernel execution:          Yes with 2 copy engine(s)
  Run time limit on kernels:                     No
  Integrated GPU sharing Host Memory:            No
  Support host page-locked memory mapping:       Yes
  Alignment requirement for Surfaces:            Yes
  Device has ECC support:                        Disabled
  Device supports Unified Addressing (UVA):      Yes
  Device supports Compute Preemption:            Yes
  Supports Cooperative Kernel Launch:            Yes
  Supports MultiDevice Co-op Kernel Launch:      Yes
  Device PCI Domain ID / Bus ID / location ID:   0 / 1 / 0
  Compute Mode:
     < Default (multiple host threads can use ::cudaSetDevice() with device simultaneously) >

deviceQuery, CUDA Driver = CUDART, CUDA Driver Version = 10.2, CUDA Runtime Version = 10.1, NumDevs = 1
Result = PASS
```
The Result = PASS indicates that the GPU is identified and can work with the installed cuda libraries.




