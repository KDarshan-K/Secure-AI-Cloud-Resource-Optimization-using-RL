import org.cloudbus.cloudsim.brokers.DatacenterBrokerSimple;
import org.cloudbus.cloudsim.cloudlets.Cloudlet;
import org.cloudbus.cloudsim.cloudlets.CloudletSimple;
import org.cloudbus.cloudsim.core.CloudSim;
import org.cloudbus.cloudsim.datacenters.DatacenterSimple;
import org.cloudbus.cloudsim.hosts.Host;
import org.cloudbus.cloudsim.hosts.HostSimple;
import org.cloudbus.cloudsim.resources.Pe;
import org.cloudbus.cloudsim.resources.PeSimple;
import org.cloudbus.cloudsim.vms.Vm;
import org.cloudbus.cloudsim.vms.VmSimple;

import java.util.*;

public class Main {

    public static void main(String[] args) {

        CloudSim simulation = new CloudSim();

        // Create Host
        List<Pe> peList = new ArrayList<>();
        peList.add(new PeSimple(1000));

        Host host = new HostSimple(2048, 10000, 1000000, peList);

        List<Host> hostList = new ArrayList<>();
        hostList.add(host);

        DatacenterSimple dc = new DatacenterSimple(simulation, hostList);

        // Create Broker
        DatacenterBrokerSimple broker = new DatacenterBrokerSimple(simulation);

        // Create VM
        Vm vm = new VmSimple(1000, 1);
        vm.setRam(512).setBw(1000).setSize(10000);

        List<Vm> vmList = List.of(vm);
        broker.submitVmList(vmList);

        // Create Cloudlet (task)
        Cloudlet cloudlet = new CloudletSimple(10000, 1);
        cloudlet.setSizes(1024);

        List<Cloudlet> cloudletList = List.of(cloudlet);
        broker.submitCloudletList(cloudletList);

        // Start simulation
        simulation.start();

        // Print results
        broker.getCloudletFinishedList().forEach(c ->
                System.out.println("Cloudlet finished at time: " + c.getFinishTime())
        );
    }
}